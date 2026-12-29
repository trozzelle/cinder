/*
 * Cinder: engine/vision_video.mm
 *
 * Native macOS video decoder: AVFoundation (MP4/MOV/M4V/WebM) and ImageIO
 * animated GIF frame extraction, sampling, white-backed sRGB RGB8 normalization,
 * pixel-budget enforcement, and RAII temp-file management.
 * Compiled with -ObjC++ -fno-objc-arc: every CF/ObjC object is released manually.
 */
#include "modalities/vision/vision_video.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cinder
{

namespace
{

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

struct CtxPtr {
	CGContextRef p = nullptr;
	~CtxPtr()
	{
		if (p)
			CGContextRelease(p);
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

inline uint32_t read_be32(const uint8_t *p)
{
	return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
	       (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

bool ci_eq(std::string_view a, std::string_view b)
{
	if (a.size() != b.size())
		return false;
	for (size_t i = 0u; i < a.size(); ++i)
		if (std::tolower(static_cast<unsigned char>(a[i])) !=
		    std::tolower(static_cast<unsigned char>(b[i])))
			return false;
	return true;
}

bool ci_prefix(std::string_view s, std::string_view p)
{
	if (s.size() < p.size())
		return false;
	return ci_eq(s.substr(0u, p.size()), p);
}

std::string lower_ext(const std::string &path)
{
	const size_t slash = path.find_last_of('/');
	const size_t dot = path.find_last_of('.');
	if (dot == std::string::npos || (slash != std::string::npos && dot < slash))
		return {};
	std::string ext = path.substr(dot);
	for (char &ch : ext)
		ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
	return ext;
}

const char *mime_for_video_ext(std::string_view ext)
{
	if (ext == ".mp4")
		return "video/mp4";
	if (ext == ".mov")
		return "video/quicktime";
	if (ext == ".m4v")
		return "video/x-m4v";
	if (ext == ".webm")
		return "video/webm";
	return nullptr;
}

bool has_gif_magic(const uint8_t *d, size_t n)
{
	return n >= 6u && (std::memcmp(d, "GIF87a", 6u) == 0 || std::memcmp(d, "GIF89a", 6u) == 0);
}

bool has_non_video_magic(const uint8_t *d, size_t n)
{
	if (n >= 8u && std::memcmp(d, "\x89PNG\r\n\x1a\n", 8u) == 0)
		return true;
	if (n >= 3u && d[0] == 0xFFu && d[1] == 0xD8u && d[2] == 0xFFu)
		return true;
	if (n >= 5u && std::memcmp(d, "%PDF-", 5u) == 0)
		return true;
	if (n >= 12u && std::memcmp(d, "RIFF", 4u) == 0 && std::memcmp(d + 8, "WEBP", 4u) == 0)
		return true;
	if (n >= 2u && d[0] == 'B' && d[1] == 'M')
		return true;
	if (n >= 4u && (std::memcmp(d, "II*\0", 4u) == 0 || std::memcmp(d, "MM\0*", 4u) == 0))
		return true;
	if (has_gif_magic(d, n))
		return true;
	return false;
}

bool mime_allows_video(std::string_view mime)
{
	if (mime.empty())
		return true;
	return ci_prefix(mime, "video/") || ci_eq(mime, "application/octet-stream");
}

/*
 * Identify supported video container (.mp4, .mov, .m4v, .webm) from container
 * magic bytes (with MIME hint for sub-flavor selection). Rejects images/PDF/garbage.
 */
bool detect_video_container_ext(const uint8_t *d, size_t n, std::string_view mime,
                                std::string &out_ext)
{
	out_ext.clear();
	if (!d || n < 4u || has_non_video_magic(d, n) || !mime_allows_video(mime))
		return false;

	/* WebM / Matroska EBML header */
	if (d[0] == 0x1Au && d[1] == 0x45u && d[2] == 0xDFu && d[3] == 0xA3u) {
		out_ext = ".webm";
		return true;
	}

	/* ISO Base Media File Format / QuickTime atom header */
	if (n >= 8u) {
		const uint32_t atom_sz = read_be32(d);
		const bool valid_sz =
			(atom_sz == 0u) || (atom_sz == 1u && n >= 16u) || (atom_sz >= 8u);
		if (!valid_sz)
			return false;
		if (std::memcmp(d + 4, "ftyp", 4u) == 0 && n >= 12u) {
			if (std::memcmp(d + 8, "qt  ", 4u) == 0 || ci_eq(mime, "video/quicktime"))
				out_ext = ".mov";
			else if (std::memcmp(d + 8, "M4V ", 4u) == 0 ||
			         std::memcmp(d + 8, "M4VH", 4u) == 0 ||
			         std::memcmp(d + 8, "M4VP", 4u) == 0 ||
			         ci_eq(mime, "video/x-m4v") || ci_eq(mime, "video/m4v"))
				out_ext = ".m4v";
			else
				out_ext = ".mp4";
			return true;
		}
		if (std::memcmp(d + 4, "moov", 4u) == 0 || std::memcmp(d + 4, "mdat", 4u) == 0 ||
		    std::memcmp(d + 4, "wide", 4u) == 0 || std::memcmp(d + 4, "free", 4u) == 0 ||
		    std::memcmp(d + 4, "skip", 4u) == 0) {
			if (ci_eq(mime, "video/mp4"))
				out_ext = ".mp4";
			else if (ci_eq(mime, "video/x-m4v") || ci_eq(mime, "video/m4v"))
				out_ext = ".m4v";
			else
				out_ext = ".mov";
			return true;
		}
	}
	return false;
}

bool cf_number_i64(CFDictionaryRef d, CFStringRef key, int64_t &v)
{
	if (!d)
		return false;
	CFTypeRef n = CFDictionaryGetValue(d, key);
	if (!n || CFGetTypeID(n) != CFNumberGetTypeID())
		return false;
	return CFNumberGetValue(static_cast<CFNumberRef>(n), kCFNumberSInt64Type, &v);
}

bool cf_number_f64(CFDictionaryRef d, CFStringRef key, double &v)
{
	if (!d)
		return false;
	CFTypeRef n = CFDictionaryGetValue(d, key);
	if (!n || CFGetTypeID(n) != CFNumberGetTypeID())
		return false;
	return CFNumberGetValue(static_cast<CFNumberRef>(n), kCFNumberFloat64Type, &v);
}

void bounded_dimensions(uint64_t src_w, uint64_t src_h, uint32_t max_dim, uint32_t &out_w,
                        uint32_t &out_h)
{
	const uint64_t longest = std::max(src_w, src_h);
	if (longest <= max_dim) {
		out_w = static_cast<uint32_t>(src_w);
		out_h = static_cast<uint32_t>(src_h);
		return;
	}
	const double scale = static_cast<double>(max_dim) / static_cast<double>(longest);
	out_w = std::clamp<uint32_t>(
		static_cast<uint32_t>(std::floor(static_cast<double>(src_w) * scale + 0.5)), 1u,
		max_dim);
	out_h = std::clamp<uint32_t>(
		static_cast<uint32_t>(std::floor(static_cast<double>(src_h) * scale + 0.5)), 1u,
		max_dim);
}

bool render_cgimage_rgb8(CGImageRef cg, uint32_t w, uint32_t h, DecodedImage &out)
{
	if (!cg || w == 0u || h == 0u)
		return false;
	CFPtr<CGColorSpaceRef> cs(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
	if (!cs.p)
		return false;
	std::vector<uint8_t> rgbx(static_cast<size_t>(w) * h * 4u, 0xFFu);
	CtxPtr ctx;
	ctx.p = CGBitmapContextCreate(rgbx.data(), w, h, 8u, static_cast<size_t>(w) * 4u, cs.p,
	                              static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) |
	                                      static_cast<uint32_t>(kCGBitmapByteOrder32Big));
	if (!ctx.p)
		return false;
	CGContextSetRGBFillColor(ctx.p, 1.0, 1.0, 1.0, 1.0);
	CGContextFillRect(ctx.p,
	                  CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)));
	CGContextSetInterpolationQuality(ctx.p, kCGInterpolationHigh);
	CGContextDrawImage(ctx.p,
	                   CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)), cg);

	out.width = w;
	out.height = h;
	out.rgb.resize(static_cast<size_t>(w) * h * 3u);
	const uint8_t *s = rgbx.data();
	uint8_t *d = out.rgb.data();
	for (size_t i = 0u, n = static_cast<size_t>(w) * h; i < n; ++i, s += 4, d += 3) {
		d[0] = s[0];
		d[1] = s[1];
		d[2] = s[2];
	}
	vision_compute_image_sha256(out);
	return true;
}

constexpr int64_t kMaxGifRawDim = 8192;

int check_gif_descriptor_bounds(const uint8_t *data, size_t len, std::string *err)
{
	if (!data || len < 13u || !has_gif_magic(data, len))
		return 0;
	const uint64_t lsd_w =
		static_cast<uint64_t>(data[6]) | (static_cast<uint64_t>(data[7]) << 8);
	const uint64_t lsd_h =
		static_cast<uint64_t>(data[8]) | (static_cast<uint64_t>(data[9]) << 8);
	if (lsd_w > static_cast<uint64_t>(kMaxGifRawDim) ||
	    lsd_h > static_cast<uint64_t>(kMaxGifRawDim) ||
	    lsd_w * lsd_h > kMaxRequestDecodedPixels)
		return fail(err, "GIF canvas dimensions exceed decompression limit", -EFBIG);

	size_t pos = 13u;
	if (data[10] & 0x80u) {
		const size_t gct = 3u * (1u << ((data[10] & 0x07u) + 1u));
		if (gct > len - pos)
			return 0;
		pos += gct;
	}
	auto skip_subblocks = [&]() {
		while (pos < len) {
			const uint8_t sz = data[pos++];
			if (sz == 0u)
				return;
			if (sz > len - pos) {
				pos = len;
				return;
			}
			pos += sz;
		}
	};
	while (pos < len) {
		const uint8_t b = data[pos];
		if (b == 0x3Bu)
			break;
		if (b == 0x21u) {
			if (pos + 2u >= len)
				break;
			pos += 2u;
			skip_subblocks();
			continue;
		}
		if (b == 0x2Cu) {
			if (pos + 10u > len)
				break;
			const uint64_t fw = static_cast<uint64_t>(data[pos + 5u]) |
			                    (static_cast<uint64_t>(data[pos + 6u]) << 8);
			const uint64_t fh = static_cast<uint64_t>(data[pos + 7u]) |
			                    (static_cast<uint64_t>(data[pos + 8u]) << 8);
			if (fw > static_cast<uint64_t>(kMaxGifRawDim) ||
			    fh > static_cast<uint64_t>(kMaxGifRawDim) ||
			    fw * fh > kMaxRequestDecodedPixels)
				return fail(err, "GIF frame dimensions exceed decompression limit",
				            -EFBIG);
			const uint8_t packed = data[pos + 9u];
			pos += 10u;
			if (packed & 0x80u) {
				const size_t lct = 3u * (1u << ((packed & 0x07u) + 1u));
				if (lct > len - pos)
					break;
				pos += lct;
			}
			if (pos >= len)
				break;
			++pos; /* LZW minimum code size */
			skip_subblocks();
			continue;
		}
		break;
	}
	return 0;
}

int decode_gif_bytes(const uint8_t *data, size_t len, const VideoLoadOptions &opt,
                     DecodedVideo &out, std::string *err)
{
	const int desc_rc = check_gif_descriptor_bounds(data, len, err);
	if (desc_rc != 0)
		return desc_rc;

	@autoreleasepool {
		CFPtr<CFDataRef> cfd(CFDataCreateWithBytesNoCopy(
			kCFAllocatorDefault, data, static_cast<CFIndex>(len), kCFAllocatorNull));
		if (!cfd.p)
			return fail(err, "failed to wrap GIF bytes", -ENOMEM);

		CFPtr<CGImageSourceRef> src(CGImageSourceCreateWithData(cfd.p, nullptr));
		if (!src.p)
			return fail(err, "unsupported or corrupt GIF data", -EINVAL);

		CFStringRef uti = CGImageSourceGetType(src.p);
		if (!uti || !CFEqual(uti, CFSTR("com.compuserve.gif")))
			return fail(err, "input is not a valid GIF container", -EINVAL);

		const size_t n_src = CGImageSourceGetCount(src.p);
		if (n_src == 0u)
			return fail(err, "GIF contains no frames", -EINVAL);

		int64_t cw = 0, ch = 0;
		bool has_cw = false, has_ch = false;
		CFPtr<CFDictionaryRef> cprops(CGImageSourceCopyProperties(src.p, nullptr));
		CFArrayRef frame_info = nullptr;
		if (cprops.p) {
			CFTypeRef raw_cgif =
				CFDictionaryGetValue(cprops.p, kCGImagePropertyGIFDictionary);
			if (raw_cgif && CFGetTypeID(raw_cgif) == CFDictionaryGetTypeID()) {
				CFDictionaryRef cgif = static_cast<CFDictionaryRef>(raw_cgif);
				has_cw = cf_number_i64(cgif, kCGImagePropertyGIFCanvasPixelWidth,
				                       cw);
				has_ch = cf_number_i64(cgif, kCGImagePropertyGIFCanvasPixelHeight,
				                       ch);
				if ((has_cw && cw > kMaxGifRawDim) ||
				    (has_ch && ch > kMaxGifRawDim) ||
				    (has_cw && has_ch && cw > 0 && ch > 0 &&
				     static_cast<uint64_t>(cw) * static_cast<uint64_t>(ch) >
				             kMaxRequestDecodedPixels))
					return fail(
						err,
						"GIF canvas dimensions exceed decompression limit",
						-EFBIG);
				if ((has_cw && cw <= 0) || (has_ch && ch <= 0))
					return fail(err, "GIF canvas has invalid dimensions",
					            -EINVAL);
				CFTypeRef raw_fi = CFDictionaryGetValue(
					cgif, kCGImagePropertyGIFFrameInfoArray);
				if (raw_fi && CFGetTypeID(raw_fi) == CFArrayGetTypeID())
					frame_info = static_cast<CFArrayRef>(raw_fi);
			}
		}

		CFPtr<CFDictionaryRef> props0(
			CGImageSourceCopyPropertiesAtIndex(src.p, 0u, nullptr));
		int64_t pw = 0, ph = 0;
		const bool has_p0_w = cf_number_i64(props0.p, kCGImagePropertyPixelWidth, pw);
		const bool has_p0_h = cf_number_i64(props0.p, kCGImagePropertyPixelHeight, ph);
		if (!has_p0_w && has_cw)
			pw = cw;
		if (!has_p0_h && has_ch)
			ph = ch;
		if (pw <= 0 || ph <= 0)
			return fail(err, "cannot determine GIF frame dimensions", -EINVAL);
		if (pw > kMaxGifRawDim || ph > kMaxGifRawDim ||
		    static_cast<uint64_t>(pw) * static_cast<uint64_t>(ph) >
		            kMaxRequestDecodedPixels)
			return fail(err, "GIF frame dimensions exceed decompression limit", -EFBIG);

		uint32_t out_w = 0u, out_h = 0u;
		bounded_dimensions(static_cast<uint64_t>(pw), static_cast<uint64_t>(ph),
		                   opt.max_frame_dim, out_w, out_h);
		const uint64_t frame_px = static_cast<uint64_t>(out_w) * out_h;
		if (frame_px > kMaxRequestDecodedPixels)
			return fail(err, "GIF frame exceeds decoded pixel budget", -EFBIG);

		std::vector<double> start_times(n_src, 0.0);
		std::vector<bool> frame_invalid_dim(n_src, false);
		double cum = 0.0;
		for (size_t i = 0u; i < n_src; ++i) {
			start_times[i] = cum;
			double delay = 0.1;
			bool got_delay = false;
			CFPtr<CFDictionaryRef> fprops(
				CGImageSourceCopyPropertiesAtIndex(src.p, i, nullptr));
			if (fprops.p) {
				int64_t fw = 0, fh = 0;
				const bool has_fw =
					cf_number_i64(fprops.p, kCGImagePropertyPixelWidth, fw);
				const bool has_fh =
					cf_number_i64(fprops.p, kCGImagePropertyPixelHeight, fh);
				if ((has_fw && fw > kMaxGifRawDim) ||
				    (has_fh && fh > kMaxGifRawDim) ||
				    (has_fw && has_fh && fw > 0 && fh > 0 &&
				     static_cast<uint64_t>(fw) * static_cast<uint64_t>(fh) >
				             kMaxRequestDecodedPixels))
					return fail(
						err,
						"GIF frame dimensions exceed decompression limit",
						-EFBIG);
				if ((has_fw && fw <= 0) || (has_fh && fh <= 0))
					frame_invalid_dim[i] = true;

				CFTypeRef raw_gif = CFDictionaryGetValue(
					fprops.p, kCGImagePropertyGIFDictionary);
				if (raw_gif && CFGetTypeID(raw_gif) == CFDictionaryGetTypeID()) {
					CFDictionaryRef gif_dict =
						static_cast<CFDictionaryRef>(raw_gif);
					double d = 0.0;
					if (cf_number_f64(gif_dict,
					                  kCGImagePropertyGIFUnclampedDelayTime,
					                  d) &&
					    std::isfinite(d) && d >= 0.01) {
						delay = d;
						got_delay = true;
					} else if (cf_number_f64(gif_dict,
					                         kCGImagePropertyGIFDelayTime, d) &&
					           std::isfinite(d) && d >= 0.01) {
						delay = d;
						got_delay = true;
					}
				}
			}
			if (!got_delay && frame_info &&
			    static_cast<CFIndex>(i) < CFArrayGetCount(frame_info)) {
				CFTypeRef item =
					CFArrayGetValueAtIndex(frame_info, static_cast<CFIndex>(i));
				if (item && CFGetTypeID(item) == CFDictionaryGetTypeID()) {
					CFDictionaryRef fdict = static_cast<CFDictionaryRef>(item);
					double d = 0.0;
					if (cf_number_f64(fdict,
					                  kCGImagePropertyGIFUnclampedDelayTime,
					                  d) &&
					    std::isfinite(d) && d >= 0.01) {
						delay = d;
					} else if (cf_number_f64(fdict,
					                         kCGImagePropertyGIFDelayTime, d) &&
					           std::isfinite(d) && d >= 0.01) {
						delay = d;
					}
				}
			}
			cum += delay;
		}
		const double duration_sec = cum;
		const double source_fps =
			(duration_sec > 0.0) ? (static_cast<double>(n_src) / duration_sec) : 10.0;
		const uint32_t total_frames_u32 =
			(n_src > static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
				? std::numeric_limits<uint32_t>::max()
				: static_cast<uint32_t>(n_src);

		const std::vector<double> sample_times =
			vision_plan_video_sample_times(duration_sec, source_fps, total_frames_u32,
		                                       opt.fps, opt.min_frames, opt.max_frames);
		if (sample_times.empty())
			return fail(err, "failed to plan GIF sample timestamps", -EINVAL);
		if (frame_px == 0u || sample_times.size() > kMaxRequestDecodedPixels / frame_px)
			return fail(err, "decoded GIF frames exceed pixel budget", -EFBIG);

		DecodedVideo result;
		result.source_fps = source_fps;
		result.duration_sec = duration_sec;
		result.frames.reserve(sample_times.size());
		result.timestamps_sec.reserve(sample_times.size());

		uint64_t total_pixels = 0u;
		for (double t : sample_times) {
			if (total_pixels > kMaxRequestDecodedPixels - frame_px)
				return fail(err, "decoded GIF frames exceed pixel budget", -EFBIG);
			total_pixels += frame_px;

			auto it = std::upper_bound(start_times.begin(), start_times.end(), t);
			size_t idx = (it == start_times.begin())
			                     ? 0u
			                     : static_cast<size_t>((it - start_times.begin()) - 1);
			if (idx >= n_src)
				idx = n_src - 1u;

			if (frame_invalid_dim[idx])
				return fail(err, "sampled GIF frame has invalid dimensions",
				            -EINVAL);

			CFPtr<CGImageRef> cg(CGImageSourceCreateImageAtIndex(src.p, idx, nullptr));
			if (!cg.p)
				return fail(err, "failed to decode GIF frame", -EINVAL);
			const size_t iw = CGImageGetWidth(cg.p);
			const size_t ih = CGImageGetHeight(cg.p);
			if (iw == 0u || ih == 0u)
				return fail(err, "decoded GIF frame has zero dimensions", -EINVAL);
			if (iw > static_cast<size_t>(kMaxGifRawDim) ||
			    ih > static_cast<size_t>(kMaxGifRawDim) ||
			    static_cast<uint64_t>(iw) * static_cast<uint64_t>(ih) >
			            kMaxRequestDecodedPixels)
				return fail(
					err,
					"decoded GIF frame dimensions exceed decompression limit",
					-EFBIG);

			DecodedImage frame;
			if (!render_cgimage_rgb8(cg.p, out_w, out_h, frame))
				return fail(err, "failed to render GIF frame to RGB8", -ENOMEM);

			result.frames.push_back(std::move(frame));
			result.timestamps_sec.push_back(t);
		}

		vision_compute_video_sha256(result);
		out = std::move(result);
		return 0;
	}
}

struct TrackLoadResult {
	NSArray<AVAssetTrack *> *tracks = nil;
	NSError *error = nil;
};

struct FrameGenResult {
	CGImageRef image = nullptr;
	CMTime actualTime = kCMTimeInvalid;
	NSError *error = nil;
};

int decode_avfoundation_url(NSURL *url, const VideoLoadOptions &opt, DecodedVideo &out,
                            std::string *err, const char *override_mime = nullptr)
{
	if (!url)
		return fail(err, "invalid video URL", -EINVAL);
	@autoreleasepool {
		NSMutableDictionary *assetOpts = [NSMutableDictionary dictionaryWithDictionary:@{
			AVURLAssetPreferPreciseDurationAndTimingKey : @YES,
			AVURLAssetReferenceRestrictionsKey :
				@(AVAssetReferenceRestrictionForbidAll),
		}];
		if (override_mime && override_mime[0] != '\0') {
			NSString *ns_mime = [NSString stringWithUTF8String:override_mime];
			if (ns_mime)
				[assetOpts setObject:ns_mime forKey:AVURLAssetOverrideMIMETypeKey];
		}
		ObjCPtr<AVURLAsset *> asset([[AVURLAsset alloc] initWithURL:url options:assetOpts]);
		if (!asset.p)
			return fail(err, "failed to initialize AVURLAsset", -EINVAL);

		SemGuard track_sem(0);
		if (!track_sem.s)
			return fail(err, "failed to create dispatch semaphore", -ENOMEM);

		TrackLoadResult track_res;
		TrackLoadResult *track_ptr = &track_res;
		dispatch_semaphore_t track_block_sem = track_sem.s;
		dispatch_retain(track_block_sem);
		[asset.p loadTracksWithMediaType:AVMediaTypeVideo
			       completionHandler:^(NSArray<AVAssetTrack *> *loaded,
		                                   NSError *loadErr) {
				 track_ptr->tracks = loaded ? [loaded retain] : nil;
				 track_ptr->error = loadErr ? [loadErr retain] : nil;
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
			return fail(err, "timed out loading video tracks", -ETIMEDOUT);
		}
		ObjCPtr<NSArray<AVAssetTrack *> *> tracks(track_res.tracks);
		ObjCPtr<NSError *> track_err(track_res.error);

		if (track_err.p && (!tracks.p || [tracks.p count] == 0u)) {
			const std::string msg = std::string("failed to load video track: ") +
			                        [[track_err.p localizedDescription] UTF8String];
			return fail(err, msg.c_str(), -EINVAL);
		}
		if (!tracks.p || [tracks.p count] == 0u)
			return fail(err, "media has no video track", -EINVAL);

		AVAssetTrack *track = [tracks.p objectAtIndex:0u];
		CMTime dur_time = [asset.p duration];
		if (!CMTIME_IS_NUMERIC(dur_time) || CMTimeGetSeconds(dur_time) <= 0.0) {
			const CMTime track_dur = [track timeRange].duration;
			if (CMTIME_IS_NUMERIC(track_dur) &&
			    (!CMTIME_IS_NUMERIC(dur_time) || CMTimeGetSeconds(track_dur) > 0.0))
				dur_time = track_dur;
		}
		if (!CMTIME_IS_NUMERIC(dur_time))
			return fail(err, "video asset has non-numeric duration", -EINVAL);
		const double duration_sec = CMTimeGetSeconds(dur_time);
		if (!std::isfinite(duration_sec) || duration_sec < 0.0)
			return fail(err, "video asset has invalid duration", -EINVAL);

		const float nominal_fps = [track nominalFrameRate];
		const double source_fps = (std::isfinite(nominal_fps) && nominal_fps > 0.0f)
		                                  ? static_cast<double>(nominal_fps)
		                                  : 24.0;
		const double total_frames_d = std::floor(duration_sec * source_fps + 0.5);
		const uint32_t total_frames =
			(total_frames_d >=
		         static_cast<double>(std::numeric_limits<uint32_t>::max()))
				? std::numeric_limits<uint32_t>::max()
				: ((total_frames_d >= 1.0) ? static_cast<uint32_t>(total_frames_d)
		                                           : 1u);

		const std::vector<double> sample_times =
			vision_plan_video_sample_times(duration_sec, source_fps, total_frames,
		                                       opt.fps, opt.min_frames, opt.max_frames);
		if (sample_times.empty())
			return fail(err, "failed to plan video sample timestamps", -EINVAL);

		ObjCPtr<AVAssetImageGenerator *> gen(
			[[AVAssetImageGenerator alloc] initWithAsset:asset.p]);
		if (!gen.p)
			return fail(err, "failed to create AVAssetImageGenerator", -ENOMEM);

		gen.p.appliesPreferredTrackTransform = YES;
		gen.p.maximumSize = CGSizeMake(static_cast<CGFloat>(opt.max_frame_dim),
		                               static_cast<CGFloat>(opt.max_frame_dim));
		const CMTime tol = CMTimeMakeWithSeconds(0.05, 600);
		gen.p.requestedTimeToleranceBefore = tol;
		gen.p.requestedTimeToleranceAfter = tol;

		DecodedVideo result;
		result.source_fps = source_fps;
		result.duration_sec = duration_sec;
		result.frames.reserve(sample_times.size());
		result.timestamps_sec.reserve(sample_times.size());

		uint32_t out_w = 0u, out_h = 0u;
		uint64_t total_pixels = 0u;

		for (size_t i = 0u; i < sample_times.size(); ++i) {
			const double t = sample_times[i];
			SemGuard frame_sem(0);
			if (!frame_sem.s)
				return fail(err, "failed to create frame semaphore", -ENOMEM);

			FrameGenResult frame_res;
			FrameGenResult *frame_ptr = &frame_res;
			const CMTime req_time = CMTimeMakeWithSeconds(t, 600);
			dispatch_semaphore_t frame_block_sem = frame_sem.s;
			dispatch_retain(frame_block_sem);

			[gen.p generateCGImageAsynchronouslyForTime:req_time
						  completionHandler:^(CGImageRef img,
			                                              CMTime actualTime,
			                                              NSError *genErr) {
						    frame_ptr->image =
							    img ? CGImageRetain(img) : nullptr;
						    frame_ptr->actualTime = actualTime;
						    frame_ptr->error =
							    genErr ? [genErr retain] : nil;
						    dispatch_semaphore_signal(frame_block_sem);
						    dispatch_release(frame_block_sem);
						  }];

			const int64_t frame_timeout_ns = 60ll * 1000000000ll;
			if (dispatch_semaphore_wait(frame_sem.s, dispatch_time(DISPATCH_TIME_NOW,
			                                                       frame_timeout_ns)) !=
			    0) {
				[gen.p cancelAllCGImageGeneration];
				dispatch_semaphore_wait(frame_sem.s, DISPATCH_TIME_FOREVER);
				CFPtr<CGImageRef> drop_img(frame_res.image);
				ObjCPtr<NSError *> drop_err(frame_res.error);
				return fail(err, "timed out decoding video frame", -ETIMEDOUT);
			}

			CFPtr<CGImageRef> cg_img(frame_res.image);
			ObjCPtr<NSError *> gen_err(frame_res.error);
			if (!cg_img.p) {
				const std::string msg =
					gen_err.p ? (std::string("failed to decode video frame: ") +
				                     [[gen_err.p localizedDescription] UTF8String])
						  : std::string("failed to decode video frame");
				return fail(err, msg.c_str(), -EINVAL);
			}

			const size_t iw = CGImageGetWidth(cg_img.p);
			const size_t ih = CGImageGetHeight(cg_img.p);
			if (iw == 0u || ih == 0u)
				return fail(err, "decoded video frame has zero dimensions",
				            -EINVAL);

			if (i == 0u)
				bounded_dimensions(iw, ih, opt.max_frame_dim, out_w, out_h);

			const uint64_t frame_px = static_cast<uint64_t>(out_w) * out_h;
			if (frame_px > kMaxRequestDecodedPixels ||
			    total_pixels > kMaxRequestDecodedPixels - frame_px)
				return fail(err, "decoded video frames exceed pixel budget",
				            -EFBIG);
			total_pixels += frame_px;

			DecodedImage frame;
			if (!render_cgimage_rgb8(cg_img.p, out_w, out_h, frame))
				return fail(err, "failed to render video frame to RGB8", -ENOMEM);

			double ts = t;
			if (CMTIME_IS_NUMERIC(frame_res.actualTime)) {
				const double actual_sec = CMTimeGetSeconds(frame_res.actualTime);
				if (std::isfinite(actual_sec) && actual_sec >= 0.0)
					ts = actual_sec;
			}
			if (!result.timestamps_sec.empty() && ts < result.timestamps_sec.back())
				ts = result.timestamps_sec.back();

			result.frames.push_back(std::move(frame));
			result.timestamps_sec.push_back(ts);
		}

		vision_compute_video_sha256(result);
		out = std::move(result);
		return 0;
	}
}

int decode_video_container_bytes(const uint8_t *data, size_t len, const std::string &ext,
                                 const VideoLoadOptions &opt, DecodedVideo &out, std::string *err)
{
	@autoreleasepool {
		NSString *ns_tmp = NSTemporaryDirectory();
		std::string dir = (ns_tmp && [ns_tmp length] > 0u)
		                          ? std::string([ns_tmp UTF8String])
		                          : std::string("/tmp/");
		if (!dir.empty() && dir.back() != '/')
			dir.push_back('/');

		std::string tmpl = dir + "cinder-vid-" +
		                   std::to_string(static_cast<long>(::getpid())) + "-XXXXXX" + ext;
		TempFileGuard guard;
		guard.fd = ::mkstemps(&tmpl[0], static_cast<int>(ext.size()));
		if (guard.fd < 0)
			return fail(err, "failed to create temporary video file",
			            -(errno ? errno : EIO));
		guard.path = tmpl;
		if (::fcntl(guard.fd, F_SETFD, FD_CLOEXEC) != 0)
			return fail(err, "failed to set FD_CLOEXEC on temporary video file",
			            -(errno ? errno : EIO));

		constexpr size_t kWriteChunk = 64u * 1024u * 1024u;
		size_t off = 0u;
		while (off < len) {
			const size_t chunk = std::min<size_t>(len - off, kWriteChunk);
			const ssize_t w = ::write(guard.fd, data + off, chunk);
			if (w < 0) {
				if (errno == EINTR)
					continue;
				return fail(err, "failed to write temporary video file",
				            -(errno ? errno : EIO));
			}
			if (w == 0)
				return fail(err, "short write to temporary video file", -EIO);
			off += static_cast<size_t>(w);
		}
		guard.close_fd();

		NSString *ns_path = [NSString stringWithUTF8String:guard.path.c_str()];
		NSURL *url = ns_path ? [NSURL fileURLWithPath:ns_path] : nil;
		return decode_avfoundation_url(url, opt, out, err);
	}
}

} /* namespace */

int vision_decode_video_bytes(const uint8_t *data, size_t len, std::string_view mime_hint,
                              const VideoLoadOptions &opt, DecodedVideo &out, std::string *err)
{
	out = DecodedVideo{};
	if (!data || len == 0u)
		return fail(err, "empty video payload", -EINVAL);
	if (len > opt.max_raw_bytes)
		return fail(err, "video payload exceeds max_raw_bytes", -EFBIG);
	if (opt.max_frame_dim == 0u)
		return fail(err, "max_frame_dim must be positive", -EINVAL);

	if (has_gif_magic(data, len) || ci_eq(mime_hint, "image/gif"))
		return decode_gif_bytes(data, len, opt, out, err);

	std::string ext;
	if (!detect_video_container_ext(data, len, mime_hint, ext))
		return fail(err, "unsupported or corrupt video payload", -EINVAL);

	return decode_video_container_bytes(data, len, ext, opt, out, err);
}

int vision_load_video_uri(std::string_view uri, const VideoLoadOptions &opt, DecodedVideo &out,
                          std::string *err, bool allow_raw_base64)
{
	out = DecodedVideo{};
	MediaLoadOptions mopt;
	mopt.allow_local_files = opt.allow_local_files;
	mopt.allow_remote_urls = opt.allow_remote_urls;
	mopt.max_raw_bytes = opt.max_raw_bytes;
	mopt.max_image_dim = opt.max_frame_dim;
	mopt.url_timeout_ms = opt.url_timeout_ms;

	std::vector<uint8_t> bytes;
	std::string mime;
	const int rc = vision_load_raw_uri(uri, mopt, bytes, mime, err, allow_raw_base64);
	if (rc != 0)
		return rc;
	return vision_decode_video_bytes(bytes.data(), bytes.size(), mime, opt, out, err);
}

int vision_load_video_file(const std::string &path, const VideoLoadOptions &opt, DecodedVideo &out,
                           std::string *err)
{
	out = DecodedVideo{};
	if (!opt.allow_local_files)
		return fail(err, "local file access is disabled for video inputs", -EPERM);
	if (opt.max_frame_dim == 0u)
		return fail(err, "max_frame_dim must be positive", -EINVAL);

	FdGuard fg(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
	if (fg.fd < 0) {
		const int e = errno ? errno : EIO;
		return fail(err, "cannot open video file", -e);
	}
	struct stat st {
	};
	if (::fstat(fg.fd, &st) != 0) {
		const int e = errno ? errno : EIO;
		return fail(err, "cannot stat video file", -e);
	}
	if (S_ISDIR(st.st_mode))
		return fail(err, "video path is a directory", -EISDIR);
	if (!S_ISREG(st.st_mode))
		return fail(err, "video path is not a regular file", -EINVAL);
	if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > opt.max_raw_bytes)
		return fail(err, "video file exceeds max_raw_bytes", -EFBIG);
	if (st.st_size == 0)
		return fail(err, "empty video file", -EINVAL);

	uint8_t hdr[64];
	size_t hn = 0u;
	while (hn < sizeof(hdr)) {
		const ssize_t r = ::read(fg.fd, hdr + hn, sizeof(hdr) - hn);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			const int e = errno ? errno : EIO;
			return fail(err, "error reading video file", -e);
		}
		if (r == 0)
			break;
		hn += static_cast<size_t>(r);
	}
	if (hn == 0u)
		return fail(err, "empty video file", -EINVAL);

	char path_buf[PATH_MAX];
	std::string resolved_path = path;
	if (::fcntl(fg.fd, F_GETPATH, path_buf) == 0 && path_buf[0] != '\0')
		resolved_path = path_buf;

	const std::string ext = lower_ext(resolved_path);
	if (has_gif_magic(hdr, hn) || ext == ".gif") {
		std::vector<uint8_t> bytes(hdr, hdr + hn);
		uint8_t chunk[65536];
		for (;;) {
			const size_t rem = opt.max_raw_bytes - bytes.size();
			const size_t want = (rem >= sizeof(chunk)) ? sizeof(chunk) : (rem + 1u);
			const ssize_t r = ::read(fg.fd, chunk, want);
			if (r < 0) {
				if (errno == EINTR)
					continue;
				const int e = errno ? errno : EIO;
				return fail(err, "error reading GIF video file", -e);
			}
			if (r == 0)
				break;
			const size_t got = static_cast<size_t>(r);
			if (got > rem)
				return fail(err, "video file exceeds max_raw_bytes", -EFBIG);
			bytes.insert(bytes.end(), chunk, chunk + got);
		}
		fg.close_fd();
		return vision_decode_video_bytes(bytes.data(), bytes.size(), "image/gif", opt, out,
		                                 err);
	}
	fg.close_fd();

	std::string container_ext;
	if (!detect_video_container_ext(hdr, hn, {}, container_ext))
		return fail(err, "unsupported or corrupt video file", -EINVAL);

	const char *override_mime = nullptr;
	if (ext != ".mp4" && ext != ".mov" && ext != ".m4v" && ext != ".webm")
		override_mime = mime_for_video_ext(container_ext);

	@autoreleasepool {
		NSString *ns_path = [NSString stringWithUTF8String:resolved_path.c_str()];
		NSURL *url = ns_path ? [NSURL fileURLWithPath:ns_path] : nil;
		return decode_avfoundation_url(url, opt, out, err, override_mime);
	}
}

} /* namespace cinder */
