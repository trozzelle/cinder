/*
 * Cinder: engine/vision_video.h
 *
 * Plain-data DecodedVideo container, sampling options, pixel-budget guard,
 * and native macOS AVFoundation / ImageIO animated-GIF decoder declarations.
 */
#ifndef CINDER_ENGINE_VISION_VIDEO_H
#define CINDER_ENGINE_VISION_VIDEO_H

#include "modalities/vision/vision_image.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

struct DecodedVideo {
	std::vector<DecodedImage> frames; /* Sampled RGB8 frames, uniform W x H */
	std::vector<double>
		timestamps_sec; /* Capture timestamps in seconds, size == frames.size() */
	double source_fps = 0.0;
	double duration_sec = 0.0;
	std::array<uint8_t, 32> sha256{}; /* SHA-256 of (n_frames_le32, frames[i].sha256...) */
};

struct VideoLoadOptions {
	bool allow_local_files = false;
	bool allow_remote_urls = false;
	double fps = 1.0;                           /* clamped [0.1, 30.0] */
	uint32_t min_frames = 2u;                   /* minimum frames when clip has >= 2 frames */
	uint32_t max_frames = 32u;                  /* hard cap per video */
	size_t max_raw_bytes = 64u * 1024u * 1024u; /* 64 MiB */
	uint32_t max_frame_dim = 4096u;             /* per-frame longest side cap */
	uint32_t url_timeout_ms = 10000u;
};

inline bool
vision_decoded_video_pixels_within_budget(const std::vector<DecodedImage> &existing_images,
                                          const std::vector<DecodedVideo> &existing_videos,
                                          const DecodedVideo &incoming,
                                          uint64_t max_pixels = kMaxRequestDecodedPixels)
{
	uint64_t total = 0u;
	auto add_img = [&](const DecodedImage &im) -> bool {
		const uint64_t px = static_cast<uint64_t>(im.width) * im.height;
		if (px > max_pixels || total > max_pixels - px)
			return false;
		total += px;
		return true;
	};
	for (const DecodedImage &im : existing_images)
		if (!add_img(im))
			return false;
	for (const DecodedVideo &v : existing_videos)
		for (const DecodedImage &im : v.frames)
			if (!add_img(im))
				return false;
	for (const DecodedImage &im : incoming.frames)
		if (!add_img(im))
			return false;
	return true;
}

/* Pure C++ helpers (implemented in vision_preprocess.cpp). */
void vision_compute_video_sha256(DecodedVideo &vid);

std::vector<double> vision_plan_video_sample_times(double duration_sec, double source_fps,
                                                   uint32_t total_frames, double target_fps,
                                                   uint32_t min_frames, uint32_t max_frames);

/* Native AVFoundation + animated GIF decoders (implemented in vision_video.mm). */
int vision_decode_video_bytes(const uint8_t *data, size_t len, std::string_view mime_hint,
                              const VideoLoadOptions &opt, DecodedVideo &out,
                              std::string *err = nullptr);

int vision_load_video_uri(std::string_view uri, const VideoLoadOptions &opt, DecodedVideo &out,
                          std::string *err = nullptr, bool allow_raw_base64 = false);

int vision_load_video_file(const std::string &path, const VideoLoadOptions &opt, DecodedVideo &out,
                           std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_VISION_VIDEO_H */
