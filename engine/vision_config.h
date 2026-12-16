/*
 * Cinder: engine/vision_config.h
 *
 * Plain-data multimodal vision configuration, canonical vision.* tensor naming
 * helpers, and vision geometry descriptors shared across ModelStore loaders,
 * preprocessors, and CPU / Metal / HIP VisionBackend implementations.
 */
#ifndef CINDER_ENGINE_VISION_CONFIG_H
#define CINDER_ENGINE_VISION_CONFIG_H

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

enum class VisionArch : uint32_t {
	None = 0u,
	Qwen3Vl = 1u, /* Qwen3-VL / Qwen3.5 / Qwen3.6 / Qwen3.8 / Qwen4 ViT */
	Pixtral = 2u, /* Mistral / Ministral Pixtral ViT */
	SigLip = 3u,  /* Gemma 3 / LLaVA-SigLIP ViT */
	Gemma4 = 4u, /* Google Gemma 4 ViT (axial 2D NeoX RoPE, 4-norm, QK/V-norm, pool+std+proj) */
	Llama4 =
		5u, /* Meta Llama 4 ViT (multi-tile + global tile, CLS, 2D complex RoPE, PixelShuffle) */
};

enum class VisionNormKind : uint8_t {
	LayerNorm = 0u,
	RmsNorm   = 1u,
};

enum class VisionActKind : uint8_t {
	GeluTanh = 0u,      /* gelu_pytorch_tanh */
	GeluExact = 1u,     /* erf GELU */
	SiluGated = 2u,     /* SwiGLU (gate + up -> silu(gate) * up) */
	GeluTanhGated = 3u, /* GeGLU tanh (gate + up -> gelu_tanh(gate) * up) */
};

enum class VisionPosEmbedKind : uint8_t {
	None = 0u,              /* Pixtral: 2D RoPE only */
	Learned2DBilinear = 1u, /* Qwen3-VL: align_corners=true bilinear 2D pos_embed + 2D RoPE */
	Learned2DBicubic = 2u,  /* SigLIP: fixed or bicubic-resized 2D pos_embed */
	Learned2DAxialSum = 3u, /* Gemma 4: table[0][x] + table[1][y] learned 2D axial table */
	LearnedFixed1D = 4u,    /* Llama 4: fixed [num_patches + 1, D] per tile (patches + CLS) */
};

enum class VisionProjectorKind : uint8_t {
	QwenSpatialMerger = 0u, /* 2x2 concat -> LN -> FC1 -> exact GELU -> FC2 */
	PixtralMergerMlp = 1u,  /* optional spatial patch merger + FC1 -> GELU -> FC2 */
	SigLipAvgPoolRms = 2u,  /* 2D avg-pool -> Gemma (1+w) RMSNorm -> Linear */
	Mlp2LayerGelu = 3u,     /* FC1 -> GELU -> FC2 (LLaVA-SigLIP / generic) */
	Gemma4PoolRmsProj =
		4u, /* KxK avg-pool * sqrt(D) -> standardize -> weightless RMSNorm -> Linear */
	Llama4PixelShuffleProj = 5u, /* PixelShuffle(0.5) -> FC1 -> GELU -> FC2 -> GELU -> Linear */
};

enum class VisionDetailLevel : uint8_t {
	Auto = 0u,
	Low  = 1u,
	High = 2u,
};

inline const char *vision_arch_name(VisionArch a)
{
	switch (a) {
	case VisionArch::None:    return "none";
	case VisionArch::Qwen3Vl: return "qwen3_vl";
	case VisionArch::Pixtral: return "pixtral";
	case VisionArch::SigLip:  return "siglip";
	case VisionArch::Gemma4:
		return "gemma4";
	case VisionArch::Llama4:
		return "llama4";
	}
	return "unknown";
}

inline bool is_vision_canonical_name(std::string_view name)
{
	return name.size() >= 7u && name.compare(0u, 7u, "vision.") == 0;
}

struct VisionConfig {
	VisionArch          arch           = VisionArch::None;
	VisionNormKind      norm_kind      = VisionNormKind::LayerNorm;
	VisionActKind       act_kind       = VisionActKind::GeluTanh;
	VisionPosEmbedKind  pos_embed_kind = VisionPosEmbedKind::None;
	VisionProjectorKind projector_kind = VisionProjectorKind::QwenSpatialMerger;

	bool has_pre_norm             = false; /* Pixtral ln_pre */
	bool has_post_norm            = false; /* SigLIP post_layernorm */
	bool has_qkv_bias             = true;
	bool has_mlp_bias             = true;
	bool has_patch_bias           = true;
	bool has_spatial_patch_merger = false; /* Pixtral 3 / Ministral 3 spatial merger */
	bool soft_emb_norm_offset_applied = false; /* GGUF Gemma3: mm.soft_emb_norm.weight already has +1 baked in */
	bool vision_rope_interleaved      = false; /* GGUF Pixtral: Q/K stored as interleaved RoPE pairs */
	bool patch_embed_channels_last =
		false; /* MLX VLM / Gemma 4 HF: kernel stored [out,(kT,)kH,kW,in] */
	bool use_bilinear_resize = false;   /* Gemma 3 / Llama 4 / HF resample==2 */
	bool has_4_norms = false;           /* Gemma 4: post-attention & post-FFN RMSNorm */
	bool has_qk_norm = false;           /* Gemma 4: per-head RMSNorm on Q and K */
	bool has_v_norm_weightless = false; /* Gemma 4: weightless per-head RMSNorm on V */
	bool use_clipped_linears = false;   /* Gemma 4 E2B/E4B: Gemma4ClippableLinear */
	bool standardize = false;           /* Gemma 4: (h - std_bias) * std_scale after pool */
	bool has_cls_token_end = false;     /* Llama 4: append 1 learnable CLS token per tile */
	bool use_bidir_image_attn_swa =
		false; /* Gemma 4: blockwise bidirectional SWA in text decoder */
	int32_t vision_feature_layer      = -1;    /* HF hidden_states index; -1 = all blocks */

	uint32_t depth                   = 0u;
	uint32_t hidden_size             = 0u;
	uint32_t intermediate_size       = 0u;
	uint32_t out_hidden_size         = 0u;
	uint32_t num_heads               = 0u;
	uint32_t in_channels             = 3u;
	uint32_t patch_size              = 16u;
	uint32_t temporal_patch_size     = 1u; /* 2 for Qwen3Vl, 1 for Pixtral/SigLIP */
	uint32_t spatial_merge_size      = 1u; /* 2 for Qwen3Vl (and Pixtral w/ merger) */
	uint32_t num_position_embeddings = 0u; /* e.g. 2304 (48x48) for Qwen3Vl */
	uint32_t image_size              = 0u; /* e.g. 896 for Gemma 3, 1024 for Pixtral */
	uint32_t mm_tokens_per_image     = 0u; /* e.g. 256 for Gemma 3 (16x16 post avg-pool) */
	uint64_t min_pixels              = 0u; /* Qwen3Vl shortest_edge (default 65536) */
	uint64_t max_pixels              = 0u; /* Qwen3Vl longest_edge (default 16777216) */
	uint64_t video_min_pixels = 0u; /* Qwen3Vl video_processor shortest_edge (default 4096) */
	uint64_t video_max_pixels =
		0u; /* Qwen3Vl video_processor longest_edge (default 25165824) */
	uint32_t pooling_kernel_size = 1u;   /* Gemma 4: KxK spatial avg-pool kernel (default 3) */
	uint32_t default_output_length = 0u; /* Gemma 4: default soft-token budget (default 280) */
	uint32_t max_tiles = 16u;            /* Llama 4: max_patches tile budget (default 16) */

	float rope_theta = 10000.0f;
	float norm_eps = 1e-6f;
	float attn_scale_override = 0.0f; /* 0 = default 1/sqrt(head_dim); 1.0 for Gemma 4 */

	float image_mean[3] = {0.5f, 0.5f, 0.5f};
	float image_std[3]  = {0.5f, 0.5f, 0.5f};

	/* Optional Qwen3-VL DeepStack intermediate ViT block indices (0-based). */
	std::vector<uint32_t> deepstack_visual_indexes;

	/* Optional multimodal framing token IDs (-1 when unset). */
	int32_t image_token_id        = -1;
	int32_t video_token_id = -1;
	int32_t vision_start_token_id = -1;
	int32_t vision_end_token_id   = -1;
	int32_t image_break_token_id  = -1;
	int32_t image_end_token_id    = -1;
	int32_t patch_token_id = -1;      /* Llama 4: <|patch|> */
	int32_t tile_x_sep_token_id = -1; /* Llama 4: <|tile_x_separator|> */
	int32_t tile_y_sep_token_id = -1; /* Llama 4: <|tile_y_separator|> */

	uint32_t head_dim() const
	{
		return (num_heads > 0u) ? (hidden_size / num_heads) : 0u;
	}

	uint32_t patch_input_dim() const
	{
		return in_channels * temporal_patch_size * patch_size * patch_size;
	}

	bool valid() const
	{
		if (arch == VisionArch::None)
			return false;
		if (depth == 0u || hidden_size == 0u || intermediate_size == 0u ||
		    out_hidden_size == 0u || num_heads == 0u ||
		    (hidden_size % num_heads) != 0u)
			return false;
		if (in_channels == 0u || patch_size == 0u ||
		    temporal_patch_size == 0u || spatial_merge_size == 0u)
			return false;
		if (static_cast<uint64_t>(patch_size) * spatial_merge_size > 0xffffffffull)
			return false;
		const uint64_t p2 = static_cast<uint64_t>(patch_size) * patch_size;
		if (p2 > 0xffffffffull)
			return false;
		const uint64_t ct = static_cast<uint64_t>(in_channels) * temporal_patch_size;
		if (ct > 0xffffffffull || ct * p2 > 0xffffffffull)
			return false;
		return true;
	}
};

/*
 * Descriptor of one expanded image placeholder span inside a multimodal prompt's
 * token sequence. Used for visual embedding injection, 3D MRoPE, and collision-free
 * multimodal PrefixCache key construction.
 */
inline bool vision_uses_native_video(const VisionConfig &cfg)
{
	return cfg.arch == VisionArch::Qwen3Vl && cfg.temporal_patch_size > 1u;
}

struct VisionImageSpan {
	uint32_t token_offset = 0u; /* First visual placeholder token index in prompt_ids */
	uint32_t n_tokens     = 0u; /* Number of visual embeddings injected (may be < span if Pixtral breaks) */
	uint32_t grid_t =
		1u; /* Post-merge temporal count (1 for images and per-slice Qwen3-VL video spans) */
	uint32_t grid_h       = 0u; /* Post-merge height (merged_h) */
	uint32_t grid_w       = 0u; /* Post-merge width (merged_w) */
	uint32_t image_index = 0u;  /* Index into GenerateRequest::images (when !is_video) */
	bool is_video = false;      /* True for native temporal video slices (Qwen3-VL) */
	uint32_t video_index = 0u;  /* Index into GenerateRequest::videos (when is_video) */
	uint32_t slice_offset =
		0u; /* Row offset into batched VisionOutput (ti * merged_h * merged_w) */
	/* Optional per-embedding prompt offsets when visual tokens are non-contiguous (e.g. Pixtral IMG_BREAK). */
	std::vector<uint32_t> explicit_token_offsets;
};

enum class VisionGpuChoice : uint8_t {
	Auto     = 0u, /* Metal for all GPU modes; Cpu for SingleCpu */
	Metal    = 1u,
	Hip      = 2u,
	Cpu      = 3u,
	Disabled = 4u, /* --no-vision */
};

inline const char *vision_gpu_name(VisionGpuChoice c)
{
	switch (c) {
	case VisionGpuChoice::Auto:     return "auto";
	case VisionGpuChoice::Metal:    return "metal";
	case VisionGpuChoice::Hip:      return "hip";
	case VisionGpuChoice::Cpu:      return "cpu";
	case VisionGpuChoice::Disabled: return "disabled";
	}
	return "unknown";
}

inline bool parse_vision_gpu(std::string_view s, VisionGpuChoice &out)
{
	if (s == "auto") {
		out = VisionGpuChoice::Auto;
		return true;
	}
	if (s == "metal") {
		out = VisionGpuChoice::Metal;
		return true;
	}
	if (s == "hip" || s == "r9700") {
		out = VisionGpuChoice::Hip;
		return true;
	}
	if (s == "cpu") {
		out = VisionGpuChoice::Cpu;
		return true;
	}
	if (s == "none" || s == "off" || s == "disabled") {
		out = VisionGpuChoice::Disabled;
		return true;
	}
	return false;
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_VISION_CONFIG_H */
