/*
 * Cinder: engine/vision_backend.h
 *
 * Format-agnostic VisionBackend interface and shared canonical vision.*
 * weight loader (dequantizing once via ModelStore::materialize_bundle() +
 * dequant_weight_row() for full ADR 0002 compliance).
 */
#ifndef CINDER_ENGINE_VISION_BACKEND_H
#define CINDER_ENGINE_VISION_BACKEND_H

#include "backend/common/backend.h"
#include "formats/model_store.h"
#include "core/vision_config.h"
#include "modalities/vision/vision_preprocess.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cinder {

class MetalRuntime;
class HipRuntime;
struct HipRuntimeConfig;

struct VisionOutput {
	uint32_t           n_tokens = 0u;
	uint32_t           d_model  = 0u;
	uint32_t           grid_t   = 1u;
	uint32_t           grid_h   = 0u; /* post-merge height (merged_h) */
	uint32_t           grid_w   = 0u; /* post-merge width (merged_w) */
	std::vector<float> embeddings;    /* [n_tokens, d_model] FP32 */
	/* Optional Qwen3-VL DeepStack: pairs of (target_llm_layer_idx, [n_tokens, d_model] FP32). */
	std::vector<std::pair<uint32_t, std::vector<float>>> deepstack;

	size_t byte_size() const
	{
		size_t total = embeddings.size() * sizeof(float);
		for (const auto &ds : deepstack)
			total += ds.second.size() * sizeof(float);
		return total;
	}
};

/*
 * Format-agnostic FP32 materialized ViT weights extracted from any ModelStore
 * (Safetensors, FITQ, GGUF --mmproj). CPU keeps them directly; Metal and HIP
 * convert linear weight matrices to FP16 on device once at load time.
 */
struct VisionClipBounds {
	float in_min = -std::numeric_limits<float>::infinity();
	float in_max = std::numeric_limits<float>::infinity();
	float out_min = -std::numeric_limits<float>::infinity();
	float out_max = std::numeric_limits<float>::infinity();

	bool has_in() const
	{
		return std::isfinite(in_min) || std::isfinite(in_max);
	}
	bool has_out() const
	{
		return std::isfinite(out_min) || std::isfinite(out_max);
	}
};

struct VisionBlockWeights {
	std::vector<float> ln1_w, ln1_b;       /* [D] */
	std::vector<float> post_attn_ln_w;     /* [D] (Gemma 4 post_attention_layernorm) */
	std::vector<float> qkv_w, qkv_b;       /* [3*D, D] / [3*D] (fused from q/k/v if split) */
	std::vector<float> q_norm_w, k_norm_w; /* [head_dim] (Gemma 4 QK-norm) */
	std::vector<float> attn_out_w, attn_out_b; /* [D, D] / [D] */
	std::vector<float> ln2_w, ln2_b;           /* [D] (pre_feedforward_layernorm for Gemma 4) */
	std::vector<float> post_ffn_ln_w;          /* [D] (Gemma 4 post_feedforward_layernorm) */
	/* Non-gated MLP (Qwen3Vl, SigLIP, Llama4): mlp_fc1 [I, D], mlp_fc2 [D, I] */
	std::vector<float> mlp_fc1_w, mlp_fc1_b;
	/* Gated MLP (Pixtral SwiGLU, Gemma 4 GeGLU): mlp_gate [I, D], mlp_up [I, D] */
	std::vector<float> mlp_gate_w, mlp_gate_b;
	std::vector<float> mlp_up_w, mlp_up_b;
	std::vector<float> mlp_fc2_w, mlp_fc2_b;
	/* Optional Gemma 4 ClippableLinear bounds (active only when cfg.use_clipped_linears) */
	VisionClipBounds clip_q, clip_k, clip_v, clip_o, clip_gate, clip_up, clip_down;
};

struct VisionMergerWeights {
	bool               postshuffle_norm = false; /* true when norm dim == merge^2 * D (DeepStack) */
	uint32_t           in_dim           = 0u;    /* fc1 input width */
	uint32_t           mid_dim          = 0u;    /* fc1 output / fc2 input width */
	std::vector<float> norm_w, norm_b;           /* [D] or [merge^2 * D] */
	std::vector<float> fc1_w, fc1_b;             /* [mid_dim, in_dim] / [mid_dim] */
	std::vector<float> fc2_w, fc2_b;             /* [out_D, mid_dim] / [out_D] */
};

struct VisionMaterializedWeights {
	VisionConfig cfg;

	/* Patch & position */
	std::vector<float> patch_w;     /* [D, patch_input_dim] */
	std::vector<float> patch_b;     /* [D] (optional) */
	std::vector<float> class_embed_w;      /* [D] (optional, Llama 4) */
	std::vector<float> pos_embed_w;        /* [num_pos, D] or [2*pos_size, D] (optional) */
	std::vector<float> pre_ln_w, pre_ln_b; /* [D] (optional, Pixtral / Llama 4) */

	std::vector<VisionBlockWeights> blocks;

	/* Post-norm (optional, SigLIP) */
	std::vector<float> post_ln_w, post_ln_b;

	/* Main projector / merger */
	VisionMergerWeights merger;
	/* Optional Pixtral spatial patch merger: [D, merge^2 * D] */
	std::vector<float>  pixtral_patch_merger_w;
	/* Optional Gemma 3/4 projector: soft_emb_norm [D], std_bias/scale [D], input_proj [out_D, D] */
	std::vector<float>  soft_emb_norm_w;
	std::vector<float> std_bias_w;
	std::vector<float> std_scale_w;
	std::vector<float>  input_proj_w;
	/* Optional Llama 4 multimodal projector linear_1 [out_D, projector_output_dim] */
	std::vector<float> llama4_proj_w;

	/* Optional Qwen3-VL DeepStack mergers matching cfg.deepstack_visual_indexes */
	std::vector<VisionMergerWeights> deepstack_mergers;
};

/*
 * Extract and validate all canonical `vision.*` tensors from `store` into
 * FP32 host matrices via materialize_bundle() + dequant_weight_row().
 * Shared by CPU, Metal, and HIP vision backends.
 */
int vision_load_materialized_weights(const ModelStore &store,
				     const VisionConfig &cfg,
				     VisionMaterializedWeights &out,
				     std::string *err = nullptr);

/*
 * Helper to compute Qwen3-VL bilinearly interpolated 2D pos_embed [N, D]
 * in spatial-merge block order (align_corners=true) or SigLIP bicubic pos_embed.
 */
int vision_compute_pos_embed_for_grid(const VisionConfig &cfg,
				      const std::vector<float> &pos_embed_w,
				      const VisionGridGeometry &geom,
				      std::vector<float> &out_pos);

/*
 * Compute 2D rotary (h_idx[N], w_idx[N]) coordinates for each patch token
 * (spatial-merge order for Qwen3Vl, row-major order for Pixtral).
 */
void vision_compute_2d_rope_coords(const VisionConfig &cfg,
				   const VisionGridGeometry &geom,
				   std::vector<uint32_t> &h_idx,
				   std::vector<uint32_t> &w_idx);

class VisionBackend {
public:
	virtual ~VisionBackend() = default;

	virtual BackendKind kind() const        = 0;
	virtual std::string device_name() const = 0;

	virtual int load(const ModelStore &store,
			 const VisionConfig &cfg,
			 std::string *err = nullptr) = 0;
	virtual int encode(const PreprocessedImage &img, VisionOutput &out,
	                   std::string *err = nullptr, std::function<void()> on_heartbeat = {}) = 0;

	virtual size_t memory_bytes() const = 0;
	virtual void   unload()             = 0;
};

std::unique_ptr<VisionBackend> create_cpu_vision_backend();
/*
 * Metal ViT backend (FP16 linear weights + FP32 activations on Apple Silicon). Returns nullptr
 * when no Metal device or kernel library is available. Implemented in engine/vision_metal.mm.
 */
std::unique_ptr<VisionBackend> create_metal_vision_backend(MetalRuntime *shared_rt = nullptr);
/* R9700 (gfx1201) ViT encoder via libamdhip64.dylib + r9700_ops.hsaco (engine/vision_hip.cpp). */
std::unique_ptr<VisionBackend> create_hip_vision_backend(HipRuntime *shared_rt = nullptr,
                                                         const HipRuntimeConfig *rt_cfg = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_VISION_BACKEND_H */
