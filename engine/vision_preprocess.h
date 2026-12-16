/*
 * Cinder: engine/vision_preprocess.h
 *
 * Pure C++20 per-family ViT image preprocessing (bicubic resizing,
 * Qwen3-VL smart_resize & spatial-merge patch packing, Pixtral, SigLIP)
 * and 3D MRoPE coordinate / axis-LUT helpers.
 */
#ifndef CINDER_ENGINE_VISION_PREPROCESS_H
#define CINDER_ENGINE_VISION_PREPROCESS_H

#include "model_config.h"
#include "vision_config.h"
#include "vision_image.h"
#include "vision_video.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder {

struct VisionGridGeometry {
	uint32_t resized_w       = 0u;
	uint32_t resized_h       = 0u;
	uint32_t grid_t          = 1u; /* 1 for still images */
	uint32_t grid_h          = 0u; /* patches vertically before spatial merge */
	uint32_t grid_w          = 0u; /* patches horizontally before spatial merge */
	uint32_t merged_h        = 0u; /* post-merge height */
	uint32_t merged_w        = 0u; /* post-merge width */
	uint32_t tile_rows = 1u;       /* Llama 4: local tile grid height (ratio_h) */
	uint32_t tile_cols = 1u;       /* Llama 4: local tile grid width (ratio_w) */
	uint32_t n_patches       = 0u; /* grid_t * grid_h * grid_w */
	uint32_t n_visual_tokens = 0u; /* embeddings emitted to text decoder */
	uint32_t n_prompt_tokens =
		0u; /* total placeholder tokens (includes Pixtral/Llama 4 separators) */
};

struct PreprocessedImage {
	VisionGridGeometry      geom{};
	uint32_t                patch_dim = 0u; /* in_channels * temporal_patch_size * patch_size^2 */
	std::vector<float>      patches;        /* [geom.n_patches, patch_dim] FP32 */
	std::array<uint8_t, 32> image_sha256{};
};

/* Fast geometry-only calculation (also used by /v1/messages/count_tokens without pixel work). */
int vision_compute_grid(const VisionConfig &cfg,
			uint32_t src_w,
			uint32_t src_h,
			VisionDetailLevel detail,
			VisionGridGeometry &out,
			std::string *err = nullptr);

/* Resize, normalize, and pack RGB8 pixels into ViT patch vectors matching cfg.arch. */
int vision_preprocess_image(const VisionConfig &cfg,
			    const DecodedImage &img,
			    VisionDetailLevel detail,
			    PreprocessedImage &out,
			    std::string *err = nullptr);

/*
 * Average per-frame timestamps across each temporal_patch_size group (padding
 * odd frame counts with the final timestamp), matching Qwen3VLProcessor.
 */
std::vector<double> vision_video_slice_timestamps(const std::vector<double> &frame_timestamps,
                                                  uint32_t temporal_patch_size);

/*
 * Geometry-only calculation for a Qwen3-VL temporal video clip (smart_resize
 * with per-frame token cap, odd frame count padded to temporal_patch_size).
 */
int vision_compute_video_grid(const VisionConfig &cfg, uint32_t n_frames, uint32_t src_w,
                              uint32_t src_h, VisionDetailLevel detail, VisionGridGeometry &out,
                              std::string *err = nullptr);

/*
 * Resize, normalize, and pack sampled RGB8 video frames into temporal tubelet
 * patch vectors [grid_t * grid_h * grid_w, 3 * T * P * P] matching Qwen3VLVideoProcessor.
 */
int vision_preprocess_video(const VisionConfig &cfg, const DecodedVideo &video,
                            VisionDetailLevel detail, PreprocessedImage &out,
                            std::string *err = nullptr);

/*
 * Build 3D MRoPE coordinates [n_tokens * 3] = (t, h, w) per prompt token and
 * scalar decode offset out_delta (<= 0 for 2D images) for Qwen-VL models.
 */
int vision_build_mrope_positions(uint32_t n_tokens,
				 const std::vector<VisionImageSpan> &spans,
				 std::vector<int32_t> &out_pos_3d,
				 int32_t &out_delta,
				 std::string *err = nullptr);

/*
 * Build per-rotary-pair axis lookup table of length rotary_dim / 2 with entries
 * in {0 = T, 1 = H, 2 = W} matching upstream contiguous and interleaved MRoPE.
 */
void vision_build_mrope_axis_lut(const MropeParams &mrope,
				 uint32_t rotary_dim,
				 std::vector<uint8_t> &out_lut);

} /* namespace cinder */

#endif /* CINDER_ENGINE_VISION_PREPROCESS_H */
