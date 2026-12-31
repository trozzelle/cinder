/*
 * Cinder: tests/test_engine_video_decode.mm
 *
 * Offline ASan/UBSan test suite for WS-5a PR 2a native video/GIF decoding:
 *   - Synthetic 3s H.264 .mp4 via AVAssetWriter + AVAssetWriterInputPixelBufferAdaptor
 *   - Synthetic 6-frame animated .gif via CGImageDestinationCreateWithURL
 *   - vision_load_video_file() & vision_load_video_uri() (data:video/mp4, data:image/gif)
 *   - Frame counts, dimensions, monotonic timestamps, dominant R/G/B colors,
 *     deterministic SHA-256, max_frame_dim downscale cap, zero temp file leaks
 *   - Security & error paths: allow_local_files=false, SSRF, max_raw_bytes, corrupt/PNG bytes
 */
#include "modalities/vision/vision_image.h"
#include "modalities/vision/vision_video.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <sys/stat.h>
#include <unistd.h>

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

std::string base64_encode(const uint8_t *data, size_t len)
{
	static const char tbl[] =
		"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve(((len + 2u) / 3u) * 4u);
	for (size_t i = 0u; i < len; i += 3u) {
		const uint32_t b0 = data[i];
		const uint32_t b1 = (i + 1u < len) ? data[i + 1u] : 0u;
		const uint32_t b2 = (i + 2u < len) ? data[i + 2u] : 0u;
		const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
		out.push_back(tbl[(v >> 18) & 63u]);
		out.push_back(tbl[(v >> 12) & 63u]);
		out.push_back((i + 1u < len) ? tbl[(v >> 6) & 63u] : '=');
		out.push_back((i + 2u < len) ? tbl[v & 63u] : '=');
	}
	return out;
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

size_t count_cinder_vid_temps()
{
	@autoreleasepool {
		NSString *ns_tmp = NSTemporaryDirectory();
		fs::path dir = (ns_tmp && [ns_tmp length] > 0u) ? fs::path([ns_tmp UTF8String])
		                                                : fs::path("/tmp");
		const std::string prefix =
			"cinder-vid-" + std::to_string(static_cast<long>(::getpid())) + "-";
		std::error_code ec;
		size_t count = 0u;
		for (const auto &entry : fs::directory_iterator(dir, ec)) {
			const std::string name = entry.path().filename().string();
			if (name.rfind(prefix, 0u) == 0u)
				++count;
		}
		return count;
	}
}

void rgb_for_second(int sec, uint8_t &r, uint8_t &g, uint8_t &b)
{
	if (sec == 0) {
		r = 255u;
		g = 0u;
		b = 0u;
	} else if (sec == 1) {
		r = 0u;
		g = 255u;
		b = 0u;
	} else {
		r = 0u;
		g = 0u;
		b = 255u;
	}
}

bool write_synthetic_mp4(const fs::path &path,
                         CGAffineTransform transform = CGAffineTransformIdentity)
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
									  fileType:AVFileTypeMPEG4
									     error:&werr]);
		if (!writer.p || werr)
			return false;

		constexpr int kWidth = 128;
		constexpr int kHeight = 96;
		constexpr int kFps = 10;
		constexpr int kTotalFrames = 30;

		NSDictionary *vid_settings = @{
			AVVideoCodecKey : AVVideoCodecTypeH264,
			AVVideoWidthKey : @(kWidth),
			AVVideoHeightKey : @(kHeight),
		};
		ObjCPtr<AVAssetWriterInput *> input([[AVAssetWriterInput alloc]
			initWithMediaType:AVMediaTypeVideo
			   outputSettings:vid_settings]);
		if (!input.p)
			return false;
		input.p.expectsMediaDataInRealTime = NO;
		input.p.transform = transform;

		NSDictionary *pix_attrs = @{
			(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
			(id)kCVPixelBufferWidthKey : @(kWidth),
			(id)kCVPixelBufferHeightKey : @(kHeight),
		};
		ObjCPtr<AVAssetWriterInputPixelBufferAdaptor *> adaptor(
			[[AVAssetWriterInputPixelBufferAdaptor alloc]
				   initWithAssetWriterInput:input.p
				sourcePixelBufferAttributes:pix_attrs]);
		if (!adaptor.p)
			return false;

		if (![writer.p canAddInput:input.p])
			return false;
		[writer.p addInput:input.p];

		if (![writer.p startWriting])
			return false;
		[writer.p startSessionAtSourceTime:kCMTimeZero];

		for (int i = 0; i < kTotalFrames; ++i) {
			int spins = 0;
			while (![input.p isReadyForMoreMediaData] && spins < 5000) {
				::usleep(1000);
				++spins;
			}
			if (![input.p isReadyForMoreMediaData])
				return false;

			CVPixelBufferRef pb = nullptr;
			CVPixelBufferPoolRef pool = [adaptor.p pixelBufferPool];
			CVReturn cvrc = kCVReturnError;
			if (pool) {
				cvrc = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool,
				                                          &pb);
			} else {
				cvrc = CVPixelBufferCreate(kCFAllocatorDefault, kWidth, kHeight,
				                           kCVPixelFormatType_32BGRA, nullptr, &pb);
			}
			if (cvrc != kCVReturnSuccess || !pb)
				return false;

			uint8_t r = 0u, g = 0u, b = 0u;
			rgb_for_second(i / kFps, r, g, b);

			CVPixelBufferLockBaseAddress(pb, 0);
			uint8_t *base = static_cast<uint8_t *>(CVPixelBufferGetBaseAddress(pb));
			const size_t stride = CVPixelBufferGetBytesPerRow(pb);
			for (int y = 0; y < kHeight; ++y) {
				uint8_t *row = base + static_cast<size_t>(y) * stride;
				for (int x = 0; x < kWidth; ++x) {
					row[x * 4 + 0] = b;
					row[x * 4 + 1] = g;
					row[x * 4 + 2] = r;
					row[x * 4 + 3] = 255u;
				}
			}
			CVPixelBufferUnlockBaseAddress(pb, 0);

			const BOOL ok = [adaptor.p appendPixelBuffer:pb
						withPresentationTime:CMTimeMake(i, kFps)];
			CVPixelBufferRelease(pb);
			if (!ok)
				return false;
		}

		[input.p markAsFinished];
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

CGImageRef create_solid_cgimage(int w, int h, uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
	CFPtr<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
	if (!cs.p)
		return nullptr;
	std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4u);
	for (size_t i = 0u; i < static_cast<size_t>(w) * h; ++i) {
		rgba[i * 4u + 0u] = static_cast<uint8_t>((static_cast<uint32_t>(r) * a) / 255u);
		rgba[i * 4u + 1u] = static_cast<uint8_t>((static_cast<uint32_t>(g) * a) / 255u);
		rgba[i * 4u + 2u] = static_cast<uint8_t>((static_cast<uint32_t>(b) * a) / 255u);
		rgba[i * 4u + 3u] = a;
	}
	CGContextRef ctx =
		CGBitmapContextCreate(rgba.data(), static_cast<size_t>(w), static_cast<size_t>(h),
	                              8u, static_cast<size_t>(w) * 4u, cs.p,
	                              static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
	                                      static_cast<uint32_t>(kCGBitmapByteOrder32Big));
	if (!ctx)
		return nullptr;
	CGImageRef img = CGBitmapContextCreateImage(ctx);
	CGContextRelease(ctx);
	return img;
}

bool write_synthetic_gif(const fs::path &path)
{
	@autoreleasepool {
		std::error_code ec;
		fs::remove(path, ec);

		NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
		NSURL *url = ns_path ? [NSURL fileURLWithPath:ns_path] : nil;
		if (!url)
			return false;

		constexpr int kWidth = 64;
		constexpr int kHeight = 48;
		constexpr size_t kFrames = 6u;

		CFPtr<CGImageDestinationRef> dest(CGImageDestinationCreateWithURL(
			reinterpret_cast<CFURLRef>(url), CFSTR("com.compuserve.gif"), kFrames,
			nullptr));
		if (!dest.p)
			return false;

		NSDictionary *file_props = @{
			(id)kCGImagePropertyGIFDictionary : @{
				(id)kCGImagePropertyGIFLoopCount : @0,
			},
		};
		CGImageDestinationSetProperties(dest.p,
		                                reinterpret_cast<CFDictionaryRef>(file_props));

		NSDictionary *frame_props = @{
			(id)kCGImagePropertyGIFDictionary : @{
				(id)kCGImagePropertyGIFUnclampedDelayTime : @0.5,
			},
		};

		for (size_t i = 0u; i < kFrames; ++i) {
			uint8_t r = 0u, g = 0u, b = 0u;
			rgb_for_second(static_cast<int>(i / 2u), r, g, b);
			CFPtr<CGImageRef> img(create_solid_cgimage(kWidth, kHeight, r, g, b, 255u));
			if (!img.p)
				return false;
			CGImageDestinationAddImage(dest.p, img.p,
			                           reinterpret_cast<CFDictionaryRef>(frame_props));
		}
		return CGImageDestinationFinalize(dest.p);
	}
}

std::vector<uint8_t> make_gif_bytes(int w, int h, size_t n_frames)
{
	@autoreleasepool {
		CFPtr<CFMutableDataRef> data(CFDataCreateMutable(kCFAllocatorDefault, 0));
		if (!data.p)
			return {};
		CFPtr<CGImageDestinationRef> dest(CGImageDestinationCreateWithData(
			data.p, CFSTR("com.compuserve.gif"), n_frames, nullptr));
		if (!dest.p)
			return {};
		NSDictionary *frame_props = @{
			(id)kCGImagePropertyGIFDictionary : @{
				(id)kCGImagePropertyGIFUnclampedDelayTime : @0.5,
			},
		};
		CFPtr<CGImageRef> img(create_solid_cgimage(w, h, 200u, 40u, 40u, 255u));
		if (!img.p)
			return {};
		for (size_t i = 0u; i < n_frames; ++i)
			CGImageDestinationAddImage(dest.p, img.p,
			                           reinterpret_cast<CFDictionaryRef>(frame_props));
		if (!CGImageDestinationFinalize(dest.p))
			return {};
		const uint8_t *p = CFDataGetBytePtr(data.p);
		const CFIndex n = CFDataGetLength(data.p);
		return std::vector<uint8_t>(p, p + n);
	}
}

bool patch_gif_frame1_dims(std::vector<uint8_t> &gif, uint16_t new_w, uint16_t new_h)
{
	if (gif.size() < 14u)
		return false;
	size_t pos = 13u;
	if (gif[10] & 0x80u)
		pos += 3u * (1u << ((gif[10] & 0x07u) + 1u));

	size_t frame_idx = 0u;
	while (pos < gif.size()) {
		const uint8_t b = gif[pos];
		if (b == 0x3Bu)
			break;
		if (b == 0x21u) {
			if (pos + 2u >= gif.size())
				return false;
			pos += 2u;
			while (pos < gif.size() && gif[pos] != 0x00u)
				pos += 1u + gif[pos];
			if (pos >= gif.size())
				return false;
			++pos;
			continue;
		}
		if (b == 0x2Cu) {
			if (pos + 10u > gif.size())
				return false;
			if (frame_idx == 1u) {
				gif[pos + 5u] = static_cast<uint8_t>(new_w & 0xFFu);
				gif[pos + 6u] = static_cast<uint8_t>((new_w >> 8) & 0xFFu);
				gif[pos + 7u] = static_cast<uint8_t>(new_h & 0xFFu);
				gif[pos + 8u] = static_cast<uint8_t>((new_h >> 8) & 0xFFu);
				return true;
			}
			++frame_idx;
			const uint8_t packed = gif[pos + 9u];
			pos += 10u;
			if (packed & 0x80u)
				pos += 3u * (1u << ((packed & 0x07u) + 1u));
			if (pos >= gif.size())
				return false;
			++pos; /* LZW minimum code size */
			while (pos < gif.size() && gif[pos] != 0x00u)
				pos += 1u + gif[pos];
			if (pos >= gif.size())
				return false;
			++pos;
			continue;
		}
		return false;
	}
	return false;
}

std::vector<uint8_t> make_test_png(uint32_t w, uint32_t h)
{
	@autoreleasepool {
		CFPtr<CFMutableDataRef> data(CFDataCreateMutable(kCFAllocatorDefault, 0));
		if (!data.p)
			return {};
		CFPtr<CGImageDestinationRef> dest(
			CGImageDestinationCreateWithData(data.p, CFSTR("public.png"), 1u, nullptr));
		if (!dest.p)
			return {};
		CFPtr<CGImageRef> img(create_solid_cgimage(static_cast<int>(w), static_cast<int>(h),
		                                           120u, 80u, 40u, 255u));
		if (!img.p)
			return {};
		CGImageDestinationAddImage(dest.p, img.p, nullptr);
		if (!CGImageDestinationFinalize(dest.p))
			return {};
		const uint8_t *p = CFDataGetBytePtr(data.p);
		const CFIndex n = CFDataGetLength(data.p);
		return std::vector<uint8_t>(p, p + n);
	}
}

void check_dominant_rgb(const DecodedImage &img, int sec)
{
	CHECK(img.width > 0u && img.height > 0u);
	CHECK(img.rgb.size() == static_cast<size_t>(img.width) * img.height * 3u);
	const uint32_t cx = img.width / 2u;
	const uint32_t cy = img.height / 2u;
	const size_t idx = (static_cast<size_t>(cy) * img.width + cx) * 3u;
	const uint8_t r = img.rgb[idx + 0u];
	const uint8_t g = img.rgb[idx + 1u];
	const uint8_t b = img.rgb[idx + 2u];
	const bool ok = (sec == 0)   ? (r > 200u && g < 80u && b < 80u)
	                : (sec == 1) ? (g > 200u && r < 80u && b < 80u)
	                             : (b > 200u && r < 80u && g < 80u);
	if (!ok)
		std::fprintf(stderr, "sec=%d got rgb=(%u, %u, %u)\n", sec, r, g, b);
	CHECK(ok);
}

void test_mp4_decode_and_uri(const fs::path &mp4_path)
{
	std::string err;
	VideoLoadOptions opt;
	opt.allow_local_files = true;
	opt.fps = 1.0;
	opt.min_frames = 2u;
	opt.max_frames = 32u;
	opt.max_frame_dim = 4096u;

	DecodedVideo vid_file;
	CHECK(vision_load_video_file(mp4_path.string(), opt, vid_file, &err) == 0);
	CHECK(vid_file.frames.size() == 3u);
	CHECK(vid_file.timestamps_sec.size() == 3u);
	CHECK_NEAR(vid_file.duration_sec, 3.0, 0.25);
	CHECK_NEAR(vid_file.source_fps, 10.0, 1.0);
	if (vid_file.frames.size() == 3u) {
		for (size_t i = 0u; i < 3u; ++i) {
			CHECK(vid_file.frames[i].width == 128u);
			CHECK(vid_file.frames[i].height == 96u);
			check_dominant_rgb(vid_file.frames[i], static_cast<int>(i));
			if (i > 0u)
				CHECK(vid_file.timestamps_sec[i] > vid_file.timestamps_sec[i - 1u]);
		}
	}

	DecodedVideo vid_file2;
	CHECK(vision_load_video_file(mp4_path.string(), opt, vid_file2, &err) == 0);
	CHECK(vid_file.sha256 == vid_file2.sha256);

	/* URI decoding via data:video/mp4;base64,... with allow_local_files=false */
	const std::vector<uint8_t> raw = read_file_bytes(mp4_path);
	CHECK(!raw.empty());
	const std::string data_uri =
		"data:video/mp4;base64," + base64_encode(raw.data(), raw.size());

	VideoLoadOptions uri_opt;
	uri_opt.allow_local_files = false;
	uri_opt.fps = 1.0;
	uri_opt.min_frames = 2u;
	uri_opt.max_frames = 32u;

	DecodedVideo vid_uri;
	CHECK(vision_load_video_uri(data_uri, uri_opt, vid_uri, &err) == 0);
	CHECK(vid_uri.frames.size() == 3u);
	CHECK(vid_uri.sha256 == vid_file.sha256);

	/* Factored raw helpers round-trip */
	std::vector<uint8_t> raw_from_uri;
	std::string mime_from_uri;
	MediaLoadOptions mopt;
	CHECK(vision_load_raw_uri(data_uri, mopt, raw_from_uri, mime_from_uri, &err) == 0);
	CHECK(raw_from_uri == raw);
	CHECK(mime_from_uri == "video/mp4");

	std::vector<uint8_t> raw_from_file;
	std::string mime_from_file;
	CHECK(vision_load_raw_file(mp4_path.string(), opt.max_raw_bytes, raw_from_file,
	                           mime_from_file, &err) == 0);
	CHECK(raw_from_file == raw);
	CHECK(mime_from_file == "video/mp4");

	/* max_frame_dim downscale cap */
	VideoLoadOptions cap_opt = opt;
	cap_opt.max_frame_dim = 64u;
	DecodedVideo vid_cap;
	CHECK(vision_load_video_file(mp4_path.string(), cap_opt, vid_cap, &err) == 0);
	CHECK(vid_cap.frames.size() == 3u);
	if (vid_cap.frames.size() == 3u) {
		CHECK(vid_cap.frames[0].width == 64u);
		CHECK(vid_cap.frames[0].height == 48u);
		check_dominant_rgb(vid_cap.frames[0], 0);
		check_dominant_rgb(vid_cap.frames[1], 1);
		check_dominant_rgb(vid_cap.frames[2], 2);
	}
}

void test_gif_decode_and_uri(const fs::path &gif_path)
{
	std::string err;
	VideoLoadOptions opt;
	opt.allow_local_files = true;
	opt.fps = 1.0;
	opt.min_frames = 2u;
	opt.max_frames = 32u;

	DecodedVideo vid_file;
	CHECK(vision_load_video_file(gif_path.string(), opt, vid_file, &err) == 0);
	CHECK(vid_file.frames.size() == 3u);
	CHECK(vid_file.timestamps_sec.size() == 3u);
	CHECK_NEAR(vid_file.duration_sec, 3.0, 0.05);
	CHECK_NEAR(vid_file.source_fps, 2.0, 0.05);
	if (vid_file.frames.size() == 3u) {
		for (size_t i = 0u; i < 3u; ++i) {
			CHECK(vid_file.frames[i].width == 64u);
			CHECK(vid_file.frames[i].height == 48u);
			check_dominant_rgb(vid_file.frames[i], static_cast<int>(i));
			if (i > 0u)
				CHECK(vid_file.timestamps_sec[i] > vid_file.timestamps_sec[i - 1u]);
		}
	}

	/* Sample all 6 frames at fps=2.0 */
	VideoLoadOptions opt2 = opt;
	opt2.fps = 2.0;
	DecodedVideo vid_6;
	CHECK(vision_load_video_file(gif_path.string(), opt2, vid_6, &err) == 0);
	CHECK(vid_6.frames.size() == 6u);

	/* URI decoding via data:image/gif;base64,... */
	const std::vector<uint8_t> raw = read_file_bytes(gif_path);
	CHECK(!raw.empty());
	const std::string data_uri =
		"data:image/gif;base64," + base64_encode(raw.data(), raw.size());
	VideoLoadOptions uri_opt;
	uri_opt.allow_local_files = false;
	uri_opt.fps = 1.0;
	uri_opt.min_frames = 2u;
	uri_opt.max_frames = 32u;

	DecodedVideo vid_uri;
	CHECK(vision_load_video_uri(data_uri, uri_opt, vid_uri, &err) == 0);
	CHECK(vid_uri.frames.size() == 3u);
	CHECK(vid_uri.sha256 == vid_file.sha256);

	/* max_frame_dim downscale cap */
	VideoLoadOptions cap_opt = opt;
	cap_opt.max_frame_dim = 32u;
	DecodedVideo vid_cap;
	CHECK(vision_load_video_file(gif_path.string(), cap_opt, vid_cap, &err) == 0);
	CHECK(vid_cap.frames.size() == 3u);
	if (vid_cap.frames.size() == 3u) {
		CHECK(vid_cap.frames[0].width == 32u);
		CHECK(vid_cap.frames[0].height == 24u);
	}
}

void test_rotated_extensionless_and_codecs(const fs::path &root, const fs::path &mp4_path,
                                           const fs::path &gif_path)
{
	std::string err;
	VideoLoadOptions opt;
	opt.allow_local_files = true;
	opt.fps = 1.0;
	opt.min_frames = 2u;
	opt.max_frames = 32u;
	opt.max_frame_dim = 4096u;

	/* (a) Rotated 90-degree portrait MP4 -> appliesPreferredTrackTransform outputs height > width */
	const fs::path portrait_path = root / "portrait_90.mp4";
	CHECK(write_synthetic_mp4(portrait_path, CGAffineTransformMakeRotation(M_PI_2)));
	DecodedVideo vid_portrait;
	CHECK(vision_load_video_file(portrait_path.string(), opt, vid_portrait, &err) == 0);
	CHECK(vid_portrait.frames.size() == 3u);
	if (vid_portrait.frames.size() == 3u) {
		for (size_t i = 0u; i < 3u; ++i) {
			CHECK(vid_portrait.frames[i].width == 96u);
			CHECK(vid_portrait.frames[i].height == 128u);
			CHECK(vid_portrait.frames[i].height > vid_portrait.frames[i].width);
			check_dominant_rgb(vid_portrait.frames[i], static_cast<int>(i));
		}
	}

	/* (c) Multi-codec RFC 6381 data: URI parsing & decode */
	const std::vector<uint8_t> raw_mp4 = read_file_bytes(mp4_path);
	CHECK(!raw_mp4.empty());
	const std::string b64_mp4 = base64_encode(raw_mp4.data(), raw_mp4.size());

	DecodedVideo baseline;
	CHECK(vision_load_video_file(mp4_path.string(), opt, baseline, &err) == 0);

	VideoLoadOptions uri_opt;
	uri_opt.allow_local_files = false;
	uri_opt.fps = 1.0;
	uri_opt.min_frames = 2u;
	uri_opt.max_frames = 32u;

	const std::string codec_uri =
		"data:video/mp4;codecs=avc1.42E01E,mp4a.40.2;base64," + b64_mp4;
	DecodedVideo vid_codec;
	CHECK(vision_load_video_uri(codec_uri, uri_opt, vid_codec, &err) == 0);
	CHECK(vid_codec.frames.size() == 3u);
	CHECK(vid_codec.sha256 == baseline.sha256);

	const std::string quoted_codec_uri =
		"data:video/mp4;codecs=\"avc1.42E01E,mp4a.40.2\";BASE64," + b64_mp4;
	std::vector<uint8_t> raw_from_quoted;
	std::string mime_from_quoted;
	MediaLoadOptions mopt;
	CHECK(vision_load_raw_uri(quoted_codec_uri, mopt, raw_from_quoted, mime_from_quoted,
	                          &err) == 0);
	CHECK(raw_from_quoted == raw_mp4);
	CHECK(mime_from_quoted == "video/mp4");

	/* Reject comma inside primary MIME type when not part of parameters */
	std::vector<uint8_t> bad_bytes;
	std::string bad_mime;
	CHECK(vision_load_raw_uri("data:text/plain,hello;base64,AAAA", mopt, bad_bytes, bad_mime,
	                          &err) == -EINVAL);

	/* (d) Extensionless local MP4, non-video extension local MP4, and extensionless local GIF */
	std::error_code ec;
	const fs::path noext_mp4 = root / "extensionless_clip";
	const fs::path bin_mp4 = root / "clip.bin";
	const fs::path noext_gif = root / "extensionless_gif";
	CHECK(fs::copy_file(mp4_path, noext_mp4, fs::copy_options::overwrite_existing, ec));
	CHECK(fs::copy_file(mp4_path, bin_mp4, fs::copy_options::overwrite_existing, ec));
	CHECK(fs::copy_file(gif_path, noext_gif, fs::copy_options::overwrite_existing, ec));

	DecodedVideo vid_noext_mp4;
	CHECK(vision_load_video_file(noext_mp4.string(), opt, vid_noext_mp4, &err) == 0);
	CHECK(vid_noext_mp4.frames.size() == 3u);
	CHECK(vid_noext_mp4.sha256 == baseline.sha256);

	DecodedVideo vid_bin_mp4;
	CHECK(vision_load_video_file(bin_mp4.string(), opt, vid_bin_mp4, &err) == 0);
	CHECK(vid_bin_mp4.frames.size() == 3u);
	CHECK(vid_bin_mp4.sha256 == baseline.sha256);

	DecodedVideo baseline_gif;
	CHECK(vision_load_video_file(gif_path.string(), opt, baseline_gif, &err) == 0);
	DecodedVideo vid_noext_gif;
	CHECK(vision_load_video_file(noext_gif.string(), opt, vid_noext_gif, &err) == 0);
	CHECK(vid_noext_gif.frames.size() == 3u);
	CHECK(vid_noext_gif.sha256 == baseline_gif.sha256);
}

void test_errors_and_security(const fs::path &root, const fs::path &mp4_path)
{
	std::string err;
	DecodedVideo out;

	/* Local files disabled -> -EPERM */
	VideoLoadOptions no_local;
	no_local.allow_local_files = false;
	CHECK(vision_load_video_file(mp4_path.string(), no_local, out, &err) == -EPERM);

	/* Remote URL disabled -> -EPERM */
	VideoLoadOptions no_remote;
	no_remote.allow_remote_urls = false;
	CHECK(vision_load_video_uri("http://127.0.0.1/x.mp4", no_remote, out, &err) == -EPERM);

	/* Remote URL enabled but loopback SSRF -> -EPERM */
	VideoLoadOptions allow_remote;
	allow_remote.allow_remote_urls = true;
	CHECK(vision_load_video_uri("http://127.0.0.1/x.mp4", allow_remote, out, &err) == -EPERM);

	/* Oversized payload -> -EFBIG */
	const std::vector<uint8_t> raw = read_file_bytes(mp4_path);
	CHECK(raw.size() > 64u);
	VideoLoadOptions tiny_cap;
	tiny_cap.allow_local_files = true;
	tiny_cap.max_raw_bytes = 64u;
	CHECK(vision_load_video_file(mp4_path.string(), tiny_cap, out, &err) == -EFBIG);
	CHECK(vision_decode_video_bytes(raw.data(), raw.size(), "video/mp4", tiny_cap, out, &err) ==
	      -EFBIG);
	const std::string data_uri =
		"data:video/mp4;base64," + base64_encode(raw.data(), raw.size());
	CHECK(vision_load_video_uri(data_uri, tiny_cap, out, &err) == -EFBIG);

	/* Empty payload -> -EINVAL */
	VideoLoadOptions def_opt;
	CHECK(vision_decode_video_bytes(nullptr, 0u, "", def_opt, out, &err) == -EINVAL);

	/* Corrupt / garbage bytes -> -EINVAL */
	const char garbage[] = "not a video container at all";
	CHECK(vision_decode_video_bytes(reinterpret_cast<const uint8_t *>(garbage),
	                                sizeof(garbage) - 1u, "", def_opt, out, &err) == -EINVAL);
	CHECK(vision_decode_video_bytes(reinterpret_cast<const uint8_t *>(garbage),
	                                sizeof(garbage) - 1u, "video/mp4", def_opt, out,
	                                &err) == -EINVAL);

	/* PNG bytes rejected as video (even with video/mp4 or image/gif mime_hint) -> -EINVAL */
	const std::vector<uint8_t> png = make_test_png(16u, 16u);
	CHECK(!png.empty());
	CHECK(vision_decode_video_bytes(png.data(), png.size(), "", def_opt, out, &err) == -EINVAL);
	CHECK(vision_decode_video_bytes(png.data(), png.size(), "video/mp4", def_opt, out, &err) ==
	      -EINVAL);
	CHECK(vision_decode_video_bytes(png.data(), png.size(), "image/gif", def_opt, out, &err) ==
	      -EINVAL);

	/* Corrupt ftyp MP4 header stages temp file and cleans it up on failure -> -EINVAL */
	const uint8_t bad_mp4[] = {
		0x00u, 0x00u, 0x00u, 0x14u, 'f', 't', 'y', 'p', 'i',   's',   'o',   'm',
		0x00u, 0x00u, 0x02u, 0x00u, 'i', 's', 'o', 'm', 0xDEu, 0xADu, 0xBEu, 0xEFu,
	};
	CHECK(vision_decode_video_bytes(bad_mp4, sizeof(bad_mp4), "video/mp4", def_opt, out,
	                                &err) == -EINVAL);

	/* (e) FIFO / named-pipe and directory rejection without blocking */
	const fs::path fifo_path = root / "test_pipe";
	CHECK(::mkfifo(fifo_path.c_str(), 0600) == 0);
	VideoLoadOptions local_opt;
	local_opt.allow_local_files = true;
	CHECK(vision_load_video_file(fifo_path.string(), local_opt, out, &err) == -EINVAL);
	CHECK(vision_load_video_file(root.string(), local_opt, out, &err) == -EISDIR);
	std::vector<uint8_t> raw_fifo;
	std::string mime_fifo;
	CHECK(vision_load_raw_file(fifo_path.string(), 1024u, raw_fifo, mime_fifo, &err) ==
	      -EINVAL);
	CHECK(vision_load_raw_file(root.string(), 1024u, raw_fifo, mime_fifo, &err) == -EISDIR);

	/* (f) Oversized frame-1 GIF and oversized canvas GIF -> -EFBIG */
	std::vector<uint8_t> bomb_frame1 = make_gif_bytes(8, 8, 2u);
	CHECK(!bomb_frame1.empty());
	CHECK(patch_gif_frame1_dims(bomb_frame1, 9000u, 9000u));
	CHECK(vision_decode_video_bytes(bomb_frame1.data(), bomb_frame1.size(), "image/gif",
	                                def_opt, out, &err) == -EFBIG);

	std::vector<uint8_t> bomb_canvas = make_gif_bytes(8, 8, 2u);
	CHECK(bomb_canvas.size() >= 10u);
	bomb_canvas[6] = static_cast<uint8_t>(9000u & 0xFFu);
	bomb_canvas[7] = static_cast<uint8_t>((9000u >> 8) & 0xFFu);
	bomb_canvas[8] = static_cast<uint8_t>(9000u & 0xFFu);
	bomb_canvas[9] = static_cast<uint8_t>((9000u >> 8) & 0xFFu);
	CHECK(vision_decode_video_bytes(bomb_canvas.data(), bomb_canvas.size(), "image/gif",
	                                def_opt, out, &err) == -EFBIG);

	/* (b) Aggregate kMaxRequestDecodedPixels (64 MP) budget enforcement -> -EFBIG */
	const std::vector<uint8_t> big_gif = make_gif_bytes(2048, 2048, 17u);
	CHECK(!big_gif.empty());
	VideoLoadOptions budget_opt;
	budget_opt.fps = 30.0;
	budget_opt.min_frames = 17u;
	budget_opt.max_frames = 17u;
	budget_opt.max_frame_dim = 4096u;
	CHECK(vision_decode_video_bytes(big_gif.data(), big_gif.size(), "image/gif", budget_opt,
	                                out, &err) == -EFBIG);
}

} /* namespace */

int main()
{
	const fs::path root =
		fs::temp_directory_path() /
		("cinder_video_decode_test_" + std::to_string(static_cast<long>(::getpid())));
	std::error_code ec;
	fs::remove_all(root, ec);
	CHECK(fs::create_directories(root, ec));

	const fs::path mp4_path = root / "synthetic.mp4";
	const fs::path gif_path = root / "synthetic.gif";
	CHECK(write_synthetic_mp4(mp4_path));
	CHECK(write_synthetic_gif(gif_path));

	const size_t temps_before = count_cinder_vid_temps();

	test_mp4_decode_and_uri(mp4_path);
	test_gif_decode_and_uri(gif_path);
	test_rotated_extensionless_and_codecs(root, mp4_path, gif_path);
	test_errors_and_security(root, mp4_path);

	const size_t temps_after = count_cinder_vid_temps();
	CHECK(temps_after == temps_before);

	fs::remove_all(root, ec);

	if (g_failures == 0)
		std::printf("test_engine_video_decode: PASS\n");
	else
		std::fprintf(stderr, "test_engine_video_decode: %d failure(s)\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
