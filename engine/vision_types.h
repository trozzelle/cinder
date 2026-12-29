/*
 * Cinder: engine/vision_types.h
 *
 * Pure zero-GPU multimodal vision grid geometry descriptor shared by
 * Tokenizer prompt expansion and ViT preprocessing without pulling in
 * platform image/video decoders.
 */
#ifndef CINDER_ENGINE_VISION_TYPES_H
#define CINDER_ENGINE_VISION_TYPES_H

#include <cstdint>

namespace cinder {

struct VisionGridGeometry {
	uint32_t resized_w       = 0u;
	uint32_t resized_h       = 0u;
	uint32_t grid_t          = 1u; /* 1 for still images */
	uint32_t grid_h          = 0u; /* patches vertically before spatial merge */
	uint32_t grid_w          = 0u; /* patches horizontally before spatial merge */
	uint32_t merged_h        = 0u; /* post-merge height */
	uint32_t merged_w        = 0u; /* post-merge width */
	uint32_t tile_rows       = 1u; /* Llama 4: local tile grid height (ratio_h) */
	uint32_t tile_cols       = 1u; /* Llama 4: local tile grid width (ratio_w) */
	uint32_t n_patches       = 0u; /* grid_t * grid_h * grid_w */
	uint32_t n_visual_tokens = 0u; /* embeddings emitted to text decoder */
	uint32_t n_prompt_tokens =
		0u; /* total placeholder tokens (includes Pixtral/Llama 4 separators) */
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_VISION_TYPES_H */
