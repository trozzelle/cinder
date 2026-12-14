/*
 * Cinder: engine/vision_image.mm
 *
 * ImageIO / CoreGraphics raster + PDF decoder, strict base64, SSRF-guarded
 * HTTP(S) loader. Compiled with -ObjC++ -fno-objc-arc: every CF/ObjC object is
 * released manually (CFPtr RAII for CF, explicit release for ObjC).
 */
#include "vision_image.h"
#include "prefix_disk_store.h"

#import <CommonCrypto/CommonDigest.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace cinder {

namespace {

constexpr uint64_t kMaxPixels = 64ull * 1024ull * 1024ull;
constexpr uint64_t kMaxTotalPixels = 64ull * 1024ull * 1024ull; /* aggregate across all PDF pages */
constexpr int      kMaxRedirects = 5;

int fail(std::string *err, const char *msg, int code)
{
	if (err)
		*err = msg;
	return code;
}

template <class T>
struct CFPtr {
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
	operator T() const { return p; }
};

/* Release-once helper for CGColorSpace/CGContext which have dedicated releasers. */
struct CtxPtr {
	CGContextRef p = nullptr;
	~CtxPtr()
	{
		if (p)
			CGContextRelease(p);
	}
};

bool is_pdf(const uint8_t *d, size_t n, std::string_view mime)
{
	if (n >= 5u && std::memcmp(d, "%PDF-", 5u) == 0)
		return true;
	constexpr std::string_view pdf = "application/pdf";
	if (mime.size() >= pdf.size()) {
		for (size_t i = 0u; i < pdf.size(); ++i)
			if (std::tolower(static_cast<unsigned char>(mime[i])) != pdf[i])
				return false;
		return true;
	}
	return false;
}

/* Strip the X byte from RGBX and publish a DecodedImage. */
void publish_rgbx(const std::vector<uint8_t> &rgbx, uint32_t w, uint32_t h,
		  std::vector<DecodedImage> &out)
{
	DecodedImage img;
	img.width  = w;
	img.height = h;
	img.rgb.resize(static_cast<size_t>(w) * h * 3u);
	const uint8_t *s = rgbx.data();
	uint8_t *d = img.rgb.data();
	for (size_t i = 0u, n = static_cast<size_t>(w) * h; i < n; ++i, s += 4, d += 3) {
		d[0] = s[0];
		d[1] = s[1];
		d[2] = s[2];
	}
	vision_compute_image_sha256(img);
	out.push_back(std::move(img));
}

/* White-filled sRGB RGBX8 context over `buf`. */
bool make_context(std::vector<uint8_t> &buf, uint32_t w, uint32_t h, CtxPtr &ctx,
		  CFPtr<CGColorSpaceRef> &cs)
{
	cs.p = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
	if (!cs.p)
		return false;
	buf.assign(static_cast<size_t>(w) * h * 4u, 0xFFu);
	ctx.p = CGBitmapContextCreate(buf.data(), w, h, 8u, static_cast<size_t>(w) * 4u, cs.p,
				      static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) |
				      static_cast<uint32_t>(kCGBitmapByteOrder32Big));
	if (!ctx.p)
		return false;
	CGContextSetRGBFillColor(ctx.p, 1.0, 1.0, 1.0, 1.0);
	CGContextFillRect(ctx.p, CGRectMake(0, 0, w, h));
	CGContextSetInterpolationQuality(ctx.p, kCGInterpolationHigh);
	return true;
}

bool cf_number_u32(CFDictionaryRef d, CFStringRef key, int64_t &v)
{
	if (!d)
		return false;
	CFTypeRef n = CFDictionaryGetValue(d, key);
	if (!n || CFGetTypeID(n) != CFNumberGetTypeID())
		return false;
	return CFNumberGetValue(static_cast<CFNumberRef>(n), kCFNumberSInt64Type, &v);
}

/* EXIF orientation -> affine transform mapping source (W x H, y-up) into the output canvas. */
CGAffineTransform orientation_transform(int o, double W, double H)
{
	switch (o) {
	case 2: return CGAffineTransformMake(-1, 0, 0, 1, W, 0);
	case 3: return CGAffineTransformMake(-1, 0, 0, -1, W, H);
	case 4: return CGAffineTransformMake(1, 0, 0, -1, 0, H);
	case 5: return CGAffineTransformMake(0, -1, -1, 0, H, W);
	case 6: return CGAffineTransformMake(0, -1, 1, 0, 0, W);
	case 7: return CGAffineTransformMake(0, 1, 1, 0, 0, 0);
	case 8: return CGAffineTransformMake(0, 1, -1, 0, H, 0);
	default: return CGAffineTransformIdentity;
	}
}

int decode_raster(const uint8_t *data, size_t len, const MediaLoadOptions &opt,
		  std::vector<DecodedImage> &out, std::string *err)
{
	@autoreleasepool {
		CFPtr<CFDataRef> cfd(CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data,
								static_cast<CFIndex>(len), kCFAllocatorNull));
		if (!cfd.p)
			return fail(err, "failed to wrap image bytes", -ENOMEM);
		CFPtr<CGImageSourceRef> src(CGImageSourceCreateWithData(cfd.p, nullptr));
		if (!src.p || CGImageSourceGetCount(src.p) == 0u)
			return fail(err, "unsupported or corrupt image data", -EINVAL);

		/* Decompression-bomb guard: inspect header properties before decoding. */
		CFPtr<CFDictionaryRef> props(CGImageSourceCopyPropertiesAtIndex(src.p, 0u, nullptr));
		int64_t pw = 0, ph = 0, orient = 1;
		if (!cf_number_u32(props.p, kCGImagePropertyPixelWidth, pw) ||
		    !cf_number_u32(props.p, kCGImagePropertyPixelHeight, ph) || pw <= 0 || ph <= 0)
			return fail(err, "cannot determine image dimensions", -EINVAL);
		if (pw > static_cast<int64_t>(opt.max_image_dim) || ph > static_cast<int64_t>(opt.max_image_dim) ||
		    static_cast<uint64_t>(pw) * static_cast<uint64_t>(ph) > kMaxPixels)
			return fail(err, "image dimensions exceed decompression limits", -EFBIG);
		cf_number_u32(props.p, kCGImagePropertyOrientation, orient);
		if (orient < 1 || orient > 8)
			orient = 1;

		CFPtr<CGImageRef> img(CGImageSourceCreateImageAtIndex(src.p, 0u, nullptr));
		if (!img.p)
			return fail(err, "image decode failed", -EINVAL);
		const size_t iw = CGImageGetWidth(img.p), ih = CGImageGetHeight(img.p);
		if (iw == 0u || ih == 0u || iw > opt.max_image_dim || ih > opt.max_image_dim ||
		    static_cast<uint64_t>(iw) * ih > kMaxPixels)
			return fail(err, "image dimensions exceed decompression limits", -EFBIG);

		const bool swap = orient >= 5;
		const uint32_t ow = static_cast<uint32_t>(swap ? ih : iw);
		const uint32_t oh = static_cast<uint32_t>(swap ? iw : ih);
		std::vector<uint8_t> buf;
		CtxPtr ctx;
		CFPtr<CGColorSpaceRef> cs;
		if (!make_context(buf, ow, oh, ctx, cs))
			return fail(err, "failed to create bitmap context", -ENOMEM);
		CGContextConcatCTM(ctx.p, orientation_transform(static_cast<int>(orient),
								static_cast<double>(iw), static_cast<double>(ih)));
		CGContextDrawImage(ctx.p, CGRectMake(0, 0, static_cast<CGFloat>(iw), static_cast<CGFloat>(ih)), img.p);
		publish_rgbx(buf, ow, oh, out);
		return 0;
	}
}

int decode_pdf(const uint8_t *data, size_t len, const MediaLoadOptions &opt,
	       std::vector<DecodedImage> &out, std::string *err)
{
	@autoreleasepool {
		CFPtr<CGDataProviderRef> prov(CGDataProviderCreateWithData(nullptr, data, len, nullptr));
		if (!prov.p)
			return fail(err, "failed to wrap PDF bytes", -ENOMEM);
		CFPtr<CGPDFDocumentRef> doc(CGPDFDocumentCreateWithProvider(prov.p));
		if (!doc.p)
			return fail(err, "invalid PDF document", -EINVAL);
		if (CGPDFDocumentIsEncrypted(doc.p) && !CGPDFDocumentUnlockWithPassword(doc.p, ""))
			return fail(err, "encrypted PDF documents are not supported", -EPERM);
		const size_t pages = CGPDFDocumentGetNumberOfPages(doc.p);
		if (pages == 0u)
			return fail(err, "PDF has no pages", -EINVAL);
		const size_t n_render = std::min<size_t>(pages, opt.max_pdf_pages);
		const double scale = static_cast<double>(std::clamp<uint32_t>(opt.pdf_dpi, 72u, 300u)) / 72.0;
		struct PdfPagePlan {
			CGPDFPageRef page  = nullptr;
			CGRect       box{};
			int          rot   = 0;
			double       rot_w = 0.0;
			double       rot_h = 0.0;
			double       bw    = 0.0;
			double       bh    = 0.0;
		};
		std::vector<PdfPagePlan> plans;
		plans.reserve(n_render);
		double total_planned_pixels = 0.0;
		for (size_t pi = 1u; pi <= n_render; ++pi) {
			CGPDFPageRef page = CGPDFDocumentGetPage(doc.p, pi); /* not owned */
			if (!page)
				return fail(err, "failed to load PDF page", -EINVAL);
			CGRect box = CGPDFPageGetBoxRect(page, kCGPDFCropBox);
			if (CGRectIsEmpty(box) || CGRectIsNull(box))
				box = CGPDFPageGetBoxRect(page, kCGPDFMediaBox);
			const double box_w = box.size.width, box_h = box.size.height;
			if (!(box_w > 0.0) || !(box_h > 0.0))
				return fail(err, "degenerate PDF page size", -EINVAL);
			const int rot = ((CGPDFPageGetRotationAngle(page) % 360) + 360) % 360;
			const bool swapped = (rot == 90 || rot == 270);
			const double rot_w = swapped ? box_h : box_w;
			const double rot_h = swapped ? box_w : box_h;
			double bw = rot_w * scale, bh = rot_h * scale;
			if (!(bw >= 1.0) || !(bh >= 1.0))
				return fail(err, "degenerate PDF page size", -EINVAL);
			const double longest = std::max(bw, bh);
			if (longest > opt.max_image_dim) {
				const double k = static_cast<double>(opt.max_image_dim) / longest;
				bw *= k;
				bh *= k;
			}
			if (bw * bh > static_cast<double>(kMaxPixels)) {
				const double k = std::sqrt(static_cast<double>(kMaxPixels) / (bw * bh)) * 0.999;
				bw *= k;
				bh *= k;
			}
			total_planned_pixels += bw * bh;
			plans.push_back(PdfPagePlan{page, box, rot, rot_w, rot_h, bw, bh});
		}
		const double global_scale =
			(total_planned_pixels > static_cast<double>(kMaxTotalPixels))
				? (std::sqrt(static_cast<double>(kMaxTotalPixels) / total_planned_pixels) * 0.999)
				: 1.0;
		uint64_t total_used_pixels = 0u;

		for (const PdfPagePlan &plan : plans) {
			CGPDFPageRef page  = plan.page;
			const CGRect box   = plan.box;
			const int    rot   = plan.rot;
			const double box_w = box.size.width, box_h = box.size.height;
			const double rot_w = plan.rot_w, rot_h = plan.rot_h;
			const double bw    = plan.bw * global_scale;
			const double bh    = plan.bh * global_scale;
			const uint32_t w = std::max<uint32_t>(1u, static_cast<uint32_t>(std::floor(bw + 0.5)));
			const uint32_t h = std::max<uint32_t>(1u, static_cast<uint32_t>(std::floor(bh + 0.5)));
			const uint64_t px = static_cast<uint64_t>(w) * h;
			if (w > opt.max_image_dim || h > opt.max_image_dim || px > kMaxPixels ||
			    total_used_pixels + px > kMaxTotalPixels)
				return fail(err, "PDF page exceeds decompression limits", -EFBIG);
			total_used_pixels += px;
			std::vector<uint8_t> buf;
			CtxPtr ctx;
			CFPtr<CGColorSpaceRef> cs;
			if (!make_context(buf, w, h, ctx, cs))
				return fail(err, "failed to create bitmap context", -ENOMEM);
			/* Explicit CTM: translate crop origin to 0, apply /Rotate (clockwise), then scale to fill. */
			CGAffineTransform rotm;
			switch (rot) {
			case 90:  rotm = CGAffineTransformMake(0, -1, 1, 0, 0, box_w); break;
			case 180: rotm = CGAffineTransformMake(-1, 0, 0, -1, box_w, box_h); break;
			case 270: rotm = CGAffineTransformMake(0, 1, -1, 0, box_h, 0); break;
			default:  rotm = CGAffineTransformIdentity; break;
			}
			CGAffineTransform ctm = CGAffineTransformMakeTranslation(-box.origin.x, -box.origin.y);
			ctm = CGAffineTransformConcat(ctm, rotm);
			ctm = CGAffineTransformConcat(ctm, CGAffineTransformMakeScale(static_cast<CGFloat>(w) / rot_w,
										      static_cast<CGFloat>(h) / rot_h));
			CGContextSaveGState(ctx.p);
			CGContextConcatCTM(ctx.p, ctm);
			CGContextClipToRect(ctx.p, CGRectMake(box.origin.x, box.origin.y, box_w, box_h));
			CGContextDrawPDFPage(ctx.p, page);
			CGContextRestoreGState(ctx.p);
			publish_rgbx(buf, w, h, out);
		}
		return 0;
	}
}

/* Resolve host and reject if any address is in the SSRF blocklist. */
int check_host_ssrf(const char *host, const char *port, std::string *err)
{
	struct addrinfo hints;
	std::memset(&hints, 0, sizeof(hints));
	hints.ai_family   = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	struct addrinfo *res = nullptr;
	const int rc = getaddrinfo(host, port, &hints, &res);
	if (rc != 0 || !res) {
		if (res)
			freeaddrinfo(res);
		return fail(err, "failed to resolve image URL host", -EHOSTUNREACH);
	}
	bool blocked = false;
	for (struct addrinfo *a = res; a; a = a->ai_next)
		if (vision_is_ip_ssrf_blocked(a->ai_addr)) {
			blocked = true;
			break;
		}
	freeaddrinfo(res);
	if (blocked)
		return fail(err, "image URL resolves to a blocked (private/loopback/link-local) address", -EPERM);
	return 0;
}

bool ip_string_ssrf_blocked(const char *text)
{
	if (!text)
		return true;
	std::string t(text);
	const size_t pct = t.find('%'); /* strip IPv6 zone id */
	if (pct != std::string::npos)
		t.resize(pct);
	struct sockaddr_in  s4;
	struct sockaddr_in6 s6;
	std::memset(&s4, 0, sizeof(s4));
	std::memset(&s6, 0, sizeof(s6));
	if (inet_pton(AF_INET, t.c_str(), &s4.sin_addr) == 1) {
		s4.sin_family = AF_INET;
		return vision_is_ip_ssrf_blocked(reinterpret_cast<const struct sockaddr *>(&s4));
	}
	if (inet_pton(AF_INET6, t.c_str(), &s6.sin6_addr) == 1) {
		s6.sin6_family = AF_INET6;
		return vision_is_ip_ssrf_blocked(reinterpret_cast<const struct sockaddr *>(&s6));
	}
	return true; /* unparseable remote address: fail closed */
}

int check_url_ssrf(NSURL *url, std::string *err)
{
	NSString *scheme = [[url scheme] lowercaseString];
	if (![scheme isEqualToString:@"http"] && ![scheme isEqualToString:@"https"])
		return fail(err, "unsupported image URL scheme", -EINVAL);
	NSString *host = [url host];
	if (!host || [host length] == 0u)
		return fail(err, "image URL has no host", -EINVAL);
	NSNumber *p = [url port];
	const int port = p ? [p intValue] : ([scheme isEqualToString:@"https"] ? 443 : 80);
	char portbuf[16];
	std::snprintf(portbuf, sizeof(portbuf), "%d", port);
	return check_host_ssrf([host UTF8String], portbuf, err);
}

} /* namespace */
} /* namespace cinder */

/* ---- NSURLSession delegate (global scope; manual retain/release) ---- */

@interface CinderFetchDelegate : NSObject <NSURLSessionDataDelegate> {
@public
	NSMutableData     *body;
	size_t             maxBytes;
	int                redirects;
	int                status;     /* 0 = ok, else negative errno */
	BOOL               ssrfBlocked;
	std::string mimeType;
	std::string        message;
	dispatch_semaphore_t done;
}
@end

@implementation CinderFetchDelegate

- (instancetype)initWithMaxBytes:(size_t)m
{
	if ((self = [super init])) {
		body      = [[NSMutableData alloc] init];
		maxBytes  = m;
		redirects = 0;
		status    = 0;
		ssrfBlocked = NO;
		done      = dispatch_semaphore_create(0);
	}
	return self;
}

- (void)dealloc
{
	[body release];
	dispatch_release(done);
	[super dealloc];
}

- (void)URLSession:(NSURLSession *)session
	      task:(NSURLSessionTask *)task
willPerformHTTPRedirection:(NSHTTPURLResponse *)response
	newRequest:(NSURLRequest *)request
 completionHandler:(void (^)(NSURLRequest *_Nullable))completionHandler
{
	(void)session;
	(void)response;
	std::string err;
	int rc = 0;
	@synchronized(self) {
		if (++redirects > cinder::kMaxRedirects) {
			rc = -ELOOP;
			err = "too many redirects fetching image URL";
		} else {
			rc = cinder::check_url_ssrf([request URL], &err);
		}
		if (rc != 0) {
			status  = rc;
			message = err;
		}
	}
	if (rc != 0) {
		[task cancel];
		completionHandler(nil);
		return;
	}
	completionHandler(request);
}

- (void)URLSession:(NSURLSession *)session
	  dataTask:(NSURLSessionDataTask *)task
didReceiveResponse:(NSURLResponse *)response
 completionHandler:(void (^)(NSURLSessionResponseDisposition))completionHandler
{
	(void)session;
	(void)task;
	bool ok = true;
	@synchronized(self) {
		if ([response isKindOfClass:[NSHTTPURLResponse class]]) {
			const NSInteger code = [(NSHTTPURLResponse *)response statusCode];
			if (code < 200 || code >= 300) {
				status  = -EIO;
				message = "image URL returned HTTP status " + std::to_string((long)code);
				ok = false;
			}
		}
		const long long exp = [response expectedContentLength];
		if (ok && exp > 0 && static_cast<unsigned long long>(exp) > maxBytes) {
			status  = -EFBIG;
			message = "image URL content exceeds max_raw_bytes";
			ok = false;
		}
		if (ok && [response MIMEType]) {
			const char *mt = [[response MIMEType] UTF8String];
			if (mt)
				mimeType = mt;
		}
	}
	completionHandler(ok ? NSURLSessionResponseAllow : NSURLSessionResponseCancel);
}

- (void)URLSession:(NSURLSession *)session
	  dataTask:(NSURLSessionDataTask *)task
    didReceiveData:(NSData *)data
{
	(void)session;
	bool over = false;
	@synchronized(self) {
		if ([body length] + [data length] > maxBytes) {
			status  = -EFBIG;
			message = "image URL content exceeds max_raw_bytes";
			over    = true;
		} else {
			[body appendData:data];
		}
	}
	if (over)
		[task cancel];
}

/* Close the DNS-rebinding TOCTOU: validate every address the transport actually connected to. */
- (void)URLSession:(NSURLSession *)session
	      task:(NSURLSessionTask *)task
didFinishCollectingMetrics:(NSURLSessionTaskMetrics *)metrics
{
	(void)session;
	bool blocked = false;
	for (NSURLSessionTaskTransactionMetrics *tm in [metrics transactionMetrics]) {
		if ([tm isProxyConnection]) {
			blocked = true;
			break;
		}
		NSString *ra = [tm remoteAddress];
		if (!ra || [ra length] == 0u)
			continue;
		if (cinder::ip_string_ssrf_blocked([ra UTF8String])) {
			blocked = true;
			break;
		}
	}
	if (!blocked)
		return;
	@synchronized(self) {
		ssrfBlocked = YES;
		status      = -EPERM;
		message     = "image URL connected to a blocked (private/loopback/link-local) address";
		[body setLength:0];
	}
	[task cancel];
}

- (void)URLSession:(NSURLSession *)session
	      task:(NSURLSessionTask *)task
didCompleteWithError:(NSError *)error
{
	(void)session;
	(void)task;
	@synchronized(self) {
		if (error && status == 0) {
			status  = ([error code] == NSURLErrorTimedOut) ? -ETIMEDOUT : -EIO;
			message = std::string("image URL fetch failed: ") +
				  [[error localizedDescription] UTF8String];
		}
	}
	dispatch_semaphore_signal(done);
}

@end

namespace cinder {

namespace {

int fetch_url(const std::string &url_str, const MediaLoadOptions &opt, std::vector<uint8_t> &bytes,
              std::string *out_mime, std::string *err)
{
	if (out_mime)
		out_mime->clear();
	@autoreleasepool {
		NSString *s = [NSString stringWithUTF8String:url_str.c_str()];
		NSURL *url = s ? [NSURL URLWithString:s] : nil;
		if (!url)
			return fail(err, "malformed image URL", -EINVAL);
		int rc = check_url_ssrf(url, err);
		if (rc != 0)
			return rc;

		NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
		const double secs = std::max<uint32_t>(opt.url_timeout_ms, 1u) / 1000.0;
		cfg.timeoutIntervalForRequest  = secs;
		cfg.timeoutIntervalForResource = secs;
		cfg.HTTPCookieStorage = nil;
		cfg.URLCache = nil;
		cfg.connectionProxyDictionary = @{};

		CinderFetchDelegate *del = [[CinderFetchDelegate alloc] initWithMaxBytes:opt.max_raw_bytes];
		NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg delegate:del delegateQueue:nil];
		NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:url
								   cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
							       timeoutInterval:secs];
		NSURLSessionDataTask *task = [session dataTaskWithRequest:req];
		[task resume];

		const int64_t wait_ns = static_cast<int64_t>(secs * 1e9) + 1000000000ll;
		if (dispatch_semaphore_wait(del->done, dispatch_time(DISPATCH_TIME_NOW, wait_ns)) != 0) {
			@synchronized(del) {
				if (del->status == 0) {
					del->status  = -ETIMEDOUT;
					del->message = "image URL fetch timed out";
				}
			}
			[task cancel];
			dispatch_semaphore_wait(del->done, dispatch_time(DISPATCH_TIME_NOW, 5000000000ll));
		}
		[session finishTasksAndInvalidate];

		int status;
		std::string msg;
		@synchronized(del) {
			if (del->ssrfBlocked)
				del->status = -EPERM;
			status = del->status;
			msg    = del->message;
			if (status == 0) {
				const uint8_t *p = static_cast<const uint8_t *>([del->body bytes]);
				bytes.assign(p, p + [del->body length]);
				if (out_mime)
					*out_mime = del->mimeType;
			}
		}
		[del release];
		if (status != 0)
			return fail(err, msg.c_str(), status);
		if (bytes.empty())
			return fail(err, "image URL returned an empty body", -EINVAL);
		return 0;
	}
}

inline void put_le32(uint8_t *p, uint32_t v)
{
	p[0] = static_cast<uint8_t>(v);
	p[1] = static_cast<uint8_t>(v >> 8);
	p[2] = static_cast<uint8_t>(v >> 16);
	p[3] = static_cast<uint8_t>(v >> 24);
}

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

bool ci_prefix(std::string_view s, std::string_view p)
{
	if (s.size() < p.size())
		return false;
	for (size_t i = 0u; i < p.size(); ++i)
		if (std::tolower(static_cast<unsigned char>(s[i])) != p[i])
			return false;
	return true;
}

size_t find_ci_substr(std::string_view hay, std::string_view needle)
{
	if (needle.empty())
		return 0u;
	if (hay.size() < needle.size())
		return std::string_view::npos;
	for (size_t i = 0u; i + needle.size() <= hay.size(); ++i) {
		bool match = true;
		for (size_t j = 0u; j < needle.size(); ++j) {
			if (std::tolower(static_cast<unsigned char>(hay[i + j])) !=
			    std::tolower(static_cast<unsigned char>(needle[j]))) {
				match = false;
				break;
			}
		}
		if (match)
			return i;
	}
	return std::string_view::npos;
}

std::string mime_from_path(const std::string &path)
{
	const size_t slash = path.find_last_of('/');
	const size_t dot = path.find_last_of('.');
	if (dot == std::string::npos || (slash != std::string::npos && dot < slash))
		return {};
	std::string ext = path.substr(dot);
	for (char &ch : ext)
		ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
	if (ext == ".gif")
		return "image/gif";
	if (ext == ".mp4")
		return "video/mp4";
	if (ext == ".mov")
		return "video/quicktime";
	if (ext == ".m4v")
		return "video/x-m4v";
	if (ext == ".webm")
		return "video/webm";
	if (ext == ".png")
		return "image/png";
	if (ext == ".jpg" || ext == ".jpeg")
		return "image/jpeg";
	if (ext == ".webp")
		return "image/webp";
	if (ext == ".pdf")
		return "application/pdf";
	return {};
}

} /* namespace */

void vision_compute_image_sha256(DecodedImage &img)
{
	uint8_t hdr[8];
	put_le32(hdr, img.width);
	put_le32(hdr + 4u, img.height);
	CC_SHA256_CTX c;
	CC_SHA256_Init(&c);
	CC_SHA256_Update(&c, hdr, sizeof(hdr));
	/* CC_LONG is 32-bit: feed large buffers in bounded chunks. */
	const uint8_t *p = img.rgb.data();
	size_t left = img.rgb.size();
	while (left > 0u) {
		const size_t n = std::min<size_t>(left, 1u << 30);
		CC_SHA256_Update(&c, p, static_cast<CC_LONG>(n));
		p += n;
		left -= n;
	}
	CC_SHA256_Final(img.sha256.data(), &c);
}

static bool ipv4_blocked(uint32_t a /* host order */)
{
	const uint32_t o1 = a >> 24;
	const uint32_t o2 = (a >> 16) & 0xFFu;
	const uint32_t o3 = (a >> 8) & 0xFFu;
	if (o1 == 198u && (o2 & 0xFEu) == 18u) /* 198.18.0.0/15 benchmarking */
		return true;
	if (o1 == 192u && o2 == 0u && o3 == 0u) /* 192.0.0.0/24 IETF protocol assignments */
		return true;
	if (o1 == 127u || o1 == 0u || o1 == 10u)
		return true;
	if (o1 == 172u && (o2 & 0xF0u) == 16u)
		return true;
	if (o1 == 192u && o2 == 168u)
		return true;
	if (o1 == 169u && o2 == 254u)
		return true;
	if (o1 == 100u && (o2 & 0xC0u) == 64u)
		return true;
	if (o1 >= 224u) /* multicast 224/4 and reserved/broadcast 240/4 */
		return true;
	return false;
}

bool vision_is_ip_ssrf_blocked(const struct sockaddr *sa)
{
	if (!sa)
		return true;
	if (sa->sa_family == AF_INET) {
		const auto *s4 = reinterpret_cast<const struct sockaddr_in *>(sa);
		return ipv4_blocked(ntohl(s4->sin_addr.s_addr));
	}
	if (sa->sa_family == AF_INET6) {
		const auto *s6 = reinterpret_cast<const struct sockaddr_in6 *>(sa);
		const uint8_t *b = s6->sin6_addr.s6_addr;
		bool zeros10 = true;
		for (int i = 0; i < 10; ++i)
			zeros10 = zeros10 && b[i] == 0u;
		if (zeros10 && b[10] == 0xFFu && b[11] == 0xFFu) {
			const uint32_t v4 = (uint32_t(b[12]) << 24) | (uint32_t(b[13]) << 16) |
					    (uint32_t(b[14]) << 8) | uint32_t(b[15]);
			return ipv4_blocked(v4);
		}
		auto be32 = [&](int i) {
			return (uint32_t(b[i]) << 24) | (uint32_t(b[i + 1]) << 16) |
			       (uint32_t(b[i + 2]) << 8) | uint32_t(b[i + 3]);
		};
		/* NAT64 64:ff9b::/96 */
		if (b[0] == 0x00u && b[1] == 0x64u && b[2] == 0xFFu && b[3] == 0x9Bu) {
			bool z = true;
			for (int i = 4; i < 12; ++i)
				z = z && b[i] == 0u;
			if (z && ipv4_blocked(be32(12)))
				return true;
		}
		/* 6to4 2002::/16 embeds the IPv4 address in bytes 2..5 */
		if (b[0] == 0x20u && b[1] == 0x02u && ipv4_blocked(be32(2)))
			return true;
		/* IPv4-compatible ::a.b.c.d */
		if (zeros10 && b[10] == 0u && b[11] == 0u && be32(12) > 1u && ipv4_blocked(be32(12)))
			return true;
		bool zeros15 = zeros10 && b[10] == 0u && b[11] == 0u && b[12] == 0u && b[13] == 0u && b[14] == 0u;
		if (zeros15 && (b[15] == 0u || b[15] == 1u)) /* :: and ::1 */
			return true;
		if ((b[0] & 0xFEu) == 0xFCu) /* fc00::/7 */
			return true;
		if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0x80u) /* fe80::/10 */
			return true;
		if (b[0] == 0xFFu) /* ff00::/8 */
			return true;
		return false;
	}
	return true;
}

int vision_decode_base64(std::string_view b64, std::vector<uint8_t> &out, size_t max_bytes,
			 std::string *err)
{
	out.clear();
	auto val = [](unsigned char c) -> int {
		if (c >= 'A' && c <= 'Z') return c - 'A';
		if (c >= 'a' && c <= 'z') return c - 'a' + 26;
		if (c >= '0' && c <= '9') return c - '0' + 52;
		if (c == '+') return 62;
		if (c == '/') return 63;
		return -1;
	};
	uint32_t acc = 0u;
	int      nq  = 0;    /* data chars in current quantum */
	int      pad = 0;    /* '=' seen in current quantum */
	bool     finished = false;
	for (const char ch : b64) {
		const unsigned char c = static_cast<unsigned char>(ch);
		if (c == '\r' || c == '\n' || c == '\t' || c == ' ')
			continue;
		if (finished)
			return fail(err, "base64: data after final padding", -EINVAL);
		if (c == '=') {
			if (nq < 2)
				return fail(err, "base64: misplaced padding", -EINVAL);
			++pad;
			if (nq + pad > 4)
				return fail(err, "base64: excess padding", -EINVAL);
			if (nq + pad == 4)
				finished = true;
			else
				continue;
		} else {
			if (pad != 0)
				return fail(err, "base64: data after padding", -EINVAL);
			const int v = val(c);
			if (v < 0)
				return fail(err, "base64: illegal character", -EINVAL);
			acc = (acc << 6) | static_cast<uint32_t>(v);
			if (++nq < 4)
				continue;
		}
		/* Complete quantum: nq data chars + pad '=' == 4. */
		const int nbytes = nq - 1;
		if (out.size() + static_cast<size_t>(nbytes) > max_bytes)
			return fail(err, "base64: decoded data exceeds size limit", -EFBIG);
		acc <<= 6 * pad;
		if (nbytes >= 1) out.push_back(static_cast<uint8_t>(acc >> 16));
		if (nbytes >= 2) out.push_back(static_cast<uint8_t>(acc >> 8));
		if (nbytes >= 3) out.push_back(static_cast<uint8_t>(acc));
		acc = 0u;
		nq = 0;
		if (!finished)
			continue;
		pad = 0;
		/* only whitespace may follow; keep `finished` to reject more data */
	}
	if (nq != 0 || (pad != 0 && !finished))
		return fail(err, "base64: truncated or unpadded input", -EINVAL);
	if (out.empty())
		return fail(err, "base64: empty payload", -EINVAL);
	return 0;
}

int vision_decode_bytes(const uint8_t *data, size_t len, std::string_view mime_hint,
			const MediaLoadOptions &opt, std::vector<DecodedImage> &out, std::string *err)
{
	if (!data || len == 0u)
		return fail(err, "empty media payload", -EINVAL);
	if (len > opt.max_raw_bytes)
		return fail(err, "media payload exceeds max_raw_bytes", -EFBIG);
	if (is_pdf(data, len, mime_hint))
		return decode_pdf(data, len, opt, out, err);
	return decode_raster(data, len, opt, out, err);
}

int vision_load_raw_uri(std::string_view uri, const MediaLoadOptions &opt,
                        std::vector<uint8_t> &out_bytes, std::string &out_mime, std::string *err,
                        bool allow_raw_base64)
{
	out_bytes.clear();
	out_mime.clear();
	if (ci_prefix(uri, "data:")) {
		std::string_view rest = uri.substr(5u);
		const size_t b64_pos = find_ci_substr(rest, ";base64,");
		if (b64_pos == std::string_view::npos) {
			if (rest.find(',') == std::string_view::npos)
				return fail(err, "malformed data URI", -EINVAL);
			return fail(err, "data URI must be base64-encoded", -EINVAL);
		}
		std::string_view header = rest.substr(0u, b64_pos);
		for (const char ch : header) {
			const unsigned char c = static_cast<unsigned char>(ch);
			if (c <= 0x20u || c == 0x7Fu)
				return fail(err, "malformed data URI header", -EINVAL);
		}
		const size_t semi = header.find(';');
		std::string_view mime = header.substr(0u, semi);
		if (mime.find(',') != std::string_view::npos)
			return fail(err, "data URI must be base64-encoded", -EINVAL);
		const int rc = vision_decode_base64(rest.substr(b64_pos + 8u), out_bytes,
		                                    opt.max_raw_bytes, err);
		if (rc == 0)
			out_mime.assign(mime.data(), mime.size());
		return rc;
	}
	if (ci_prefix(uri, "http://") || ci_prefix(uri, "https://")) {
		if (!opt.allow_remote_urls)
			return fail(err,
				    "remote image URLs are disabled; pass data: base64 or enable --allow-image-urls",
				    -EPERM);
		return fetch_url(std::string(uri), opt, out_bytes, &out_mime, err);
	}
	if (allow_raw_base64 && uri.find(':') == std::string_view::npos)
		return vision_decode_base64(uri, out_bytes, opt.max_raw_bytes, err);
	return fail(err, "unsupported media URI (expected data:, http(s)://, or raw base64)", -EINVAL);
}

int vision_load_raw_file(const std::string &path, size_t max_raw_bytes,
                         std::vector<uint8_t> &out_bytes, std::string &out_mime, std::string *err)
{
	out_bytes.clear();
	out_mime.clear();
	FdGuard fg(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
	if (fg.fd < 0) {
		const int e = errno ? errno : EIO;
		return fail(err, "cannot open media file", -e);
	}
	struct stat st {
	};
	if (::fstat(fg.fd, &st) != 0) {
		const int e = errno ? errno : EIO;
		return fail(err, "cannot stat media file", -e);
	}
	if (S_ISDIR(st.st_mode))
		return fail(err, "media path is a directory", -EISDIR);
	if (!S_ISREG(st.st_mode))
		return fail(err, "media path is not a regular file", -EINVAL);
	if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > max_raw_bytes)
		return fail(err, "media file exceeds max_raw_bytes", -EFBIG);

	uint8_t chunk[65536];
	for (;;) {
		const size_t rem = max_raw_bytes - out_bytes.size();
		const size_t want = (rem >= sizeof(chunk)) ? sizeof(chunk) : (rem + 1u);
		const ssize_t n = ::read(fg.fd, chunk, want);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			out_bytes.clear();
			const int e = errno ? errno : EIO;
			return fail(err, "error reading media file", -e);
		}
		if (n == 0)
			break;
		const size_t got = static_cast<size_t>(n);
		if (got > rem) {
			out_bytes.clear();
			return fail(err, "media file exceeds max_raw_bytes", -EFBIG);
		}
		out_bytes.insert(out_bytes.end(), chunk, chunk + got);
	}
	out_mime = mime_from_path(path);
	return 0;
}

int vision_load_media_uri(std::string_view uri, const MediaLoadOptions &opt,
                          std::vector<DecodedImage> &out, std::string *err, bool allow_raw_base64)
{
	std::vector<uint8_t> bytes;
	std::string mime;
	const int rc = vision_load_raw_uri(uri, opt, bytes, mime, err, allow_raw_base64);
	if (rc != 0)
		return rc;
	return vision_decode_bytes(bytes.data(), bytes.size(), mime, opt, out, err);
}

int vision_load_media_file(const std::string &path, const MediaLoadOptions &opt,
                           std::vector<DecodedImage> &out, std::string *err)
{
	if (!opt.allow_local_files)
		return fail(err, "local file access is disabled for media inputs", -EPERM);
	std::vector<uint8_t> bytes;
	std::string mime;
	const int rc = vision_load_raw_file(path, opt.max_raw_bytes, bytes, mime, err);
	if (rc != 0)
		return rc;
	return vision_decode_bytes(bytes.data(), bytes.size(), {}, opt, out, err);
}

} /* namespace cinder */
