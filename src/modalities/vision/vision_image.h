/*
 * Cinder: engine/vision_image.h
 *
 * Zero-dependency macOS ImageIO + CoreGraphics (CGPDFDocument) raster/PDF
 * decoder, strict base64 / data-URI parser, and opt-in SSRF-guarded HTTP(S)
 * media loader producing content-addressed RGB8 DecodedImage buffers.
 */
#ifndef CINDER_ENGINE_VISION_IMAGE_H
#define CINDER_ENGINE_VISION_IMAGE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct sockaddr;

namespace cinder {

struct DecodedImage {
	uint32_t                  width  = 0u;
	uint32_t                  height = 0u;
	std::vector<uint8_t>      rgb; /* tightly packed RGB8, size == width * height * 3 */
	std::array<uint8_t, 32>   sha256{}; /* SHA-256 of (width_le32, height_le32, rgb) */
};

struct MediaLoadOptions {
	bool     allow_local_files = false; /* CLI only; MUST remain false for HTTP server */
	bool     allow_remote_urls = false; /* gated by --allow-image-urls (default false) */
	uint32_t max_pdf_pages     = 16u;   /* --max-pdf-pages */
	uint32_t pdf_dpi           = 150u;  /* --pdf-dpi, clamped [72, 300] */
	size_t   max_raw_bytes     = 32u * 1024u * 1024u;
	uint32_t max_image_dim     = 8192u; /* decompression bomb guard: <= 8192 px & <= 64 MP */
	uint32_t url_timeout_ms    = 10000u;
};

/* Aggregate decoded pixel cap across all images/pages in one HTTP request (64 MP ~= 192 MiB RGB8). */
inline constexpr uint64_t kMaxRequestDecodedPixels = 64ull * 1024ull * 1024ull;

inline bool vision_decoded_pixels_within_budget(const std::vector<DecodedImage> &existing,
						const std::vector<DecodedImage> &incoming,
						uint64_t max_pixels = kMaxRequestDecodedPixels)
{
	uint64_t total = 0u;
	for (const DecodedImage &im : existing) {
		const uint64_t px = static_cast<uint64_t>(im.width) * im.height;
		if (px > max_pixels || total > max_pixels - px)
			return false;
		total += px;
	}
	for (const DecodedImage &im : incoming) {
		const uint64_t px = static_cast<uint64_t>(im.width) * im.height;
		if (px > max_pixels || total > max_pixels - px)
			return false;
		total += px;
	}
	return true;
}

/* Compute deterministic SHA-256 over (width, height, rgb) and store into img.sha256. */
void vision_compute_image_sha256(DecodedImage &img);

/*
 * SSRF blocklist classifier for IPv4/IPv6 socket addresses. Returns true if the
 * address is loopback, RFC1918 private, link-local/metadata, carrier-grade NAT,
 * ULA, unspecified, multicast, or an IPv4-mapped IPv6 form of a blocked address.
 */
bool vision_is_ip_ssrf_blocked(const struct sockaddr *sa);

/* Strict base64 decoder ignoring ASCII whitespace, bounded by max_bytes. */
int vision_decode_base64(std::string_view b64,
			 std::vector<uint8_t> &out,
			 size_t max_bytes,
			 std::string *err = nullptr);

/*
 * Decode raw image (PNG/JPEG/WebP/GIF/HEIC/TIFF/BMP) or PDF bytes into one or
 * more sRGB RGB8 DecodedImages (composited over white, EXIF orientation applied).
 * Appends decoded images to `out`.
 */
int vision_decode_bytes(const uint8_t *data,
			size_t len,
			std::string_view mime_hint,
			const MediaLoadOptions &opt,
			std::vector<DecodedImage> &out,
			std::string *err = nullptr);

/*
 * Fetch raw media bytes from a `data:<mime>;base64,...` URI, optional `http(s)://`
 * URL (only when opt.allow_remote_urls == true, with SSRF + redirect + size checks),
 * or raw base64 fallback when `allow_raw_base64 == true`.
 */
int vision_load_raw_uri(std::string_view uri, const MediaLoadOptions &opt,
                        std::vector<uint8_t> &out_bytes, std::string &out_mime,
                        std::string *err = nullptr, bool allow_raw_base64 = false);

/* Load raw bytes from a local file bounded by max_raw_bytes (caller checks allow_local_files). */
int vision_load_raw_file(const std::string &path, size_t max_raw_bytes,
                         std::vector<uint8_t> &out_bytes, std::string &out_mime,
                         std::string *err = nullptr);

/*
 * Load media from a `data:<mime>;base64,...` URI, optional `http(s)://` URL
 * (only when opt.allow_remote_urls == true, with SSRF + redirect + size checks),
 * or raw base64 fallback when `allow_raw_base64 == true`.
 */
int vision_load_media_uri(std::string_view uri,
			  const MediaLoadOptions &opt,
			  std::vector<DecodedImage> &out,
			  std::string *err = nullptr,
			  bool allow_raw_base64 = false);

/* Load local image or PDF file (requires opt.allow_local_files == true). */
int vision_load_media_file(const std::string &path,
			   const MediaLoadOptions &opt,
			   std::vector<DecodedImage> &out,
			   std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_VISION_IMAGE_H */
