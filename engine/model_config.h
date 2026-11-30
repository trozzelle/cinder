/*
 * Cinder Stage 2b.1: engine/model_config.h
 *
 * Plain-data model configuration, GGUF quantization metadata, and tensor
 * descriptors shared across the GGUF reader, CPU reference backend,
 * Apple Silicon Metal 4 backend, R9700 HIP 7 backend, and DualGpuEngine.
 */
#ifndef CINDER_ENGINE_MODEL_CONFIG_H
#define CINDER_ENGINE_MODEL_CONFIG_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinder {

enum class ArchKind : uint32_t {
	Llama  = 0,
	Qwen2  = 1,
	Qwen3  = 2,
	Qwen35 = 3,
};

enum class LayerKind : uint32_t {
	FullAttention   = 0,
	LinearAttention = 1, /* Qwen3.5 / Qwen3.6 Gated DeltaNet */
};

/* Matches upstream ggml_type numeric IDs in GGUF v2/v3 */
enum class GgmlType : uint32_t {
	F32  = 0,
	F16  = 1,
	Q4_0 = 2,
	Q8_0 = 8,
	Q4_K = 12,
	Q5_K = 13,
	Q6_K = 14,
	BF16 = 30,
	Unknown = 0xFFFFFFFFu,
};

inline uint32_t ggml_block_size(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:
	case GgmlType::F16:
	case GgmlType::BF16: return 1u;
	case GgmlType::Q4_0:
	case GgmlType::Q8_0: return 32u;
	case GgmlType::Q4_K:
	case GgmlType::Q5_K:
	case GgmlType::Q6_K: return 256u;
	default:             return 0u;
	}
}

inline size_t ggml_type_size(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:  return 4u;
	case GgmlType::F16:  return 2u;
	case GgmlType::BF16: return 2u;
	case GgmlType::Q4_0: return 18u;  /* fp16 d + 16 B nibbles */
	case GgmlType::Q8_0: return 34u;  /* fp16 d + 32 B int8 */
	case GgmlType::Q4_K: return 144u; /* fp16 d, dmin + 12 B scales + 128 B qs */
	case GgmlType::Q5_K: return 176u; /* fp16 d, dmin + 12 B scales + 32 B qh + 128 B qs */
	case GgmlType::Q6_K: return 210u; /* 128 B ql + 64 B qh + 16 B scales + fp16 d */
	default:             return 0u;
	}
}

inline bool ggml_type_supported(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:
	case GgmlType::F16:
	case GgmlType::BF16:
	case GgmlType::Q8_0:
	case GgmlType::Q4_K:
	case GgmlType::Q5_K:
	case GgmlType::Q6_K:
		return true;
	default:
		return false;
	}
}

inline size_t ggml_row_nbytes(GgmlType t, uint64_t ne0)
{
	uint32_t bs = ggml_block_size(t);
	size_t ts = ggml_type_size(t);
	if (bs == 0u || ts == 0u || (ne0 % bs) != 0u)
		return 0u;
	return static_cast<size_t>(ne0 / bs) * ts;
}

struct TensorView {
	std::string    name;
	GgmlType       type   = GgmlType::Unknown;
	uint32_t       ndims  = 0;
	uint64_t       dims[4] = {1, 1, 1, 1}; /* GGML order: dims[0] is innermost / row width */
	const uint8_t *data   = nullptr;
	size_t         nbytes = 0;

	uint64_t nelements() const
	{
		uint64_t n = 1;
		for (uint32_t i = 0; i < ndims && i < 4; i++)
			n *= dims[i];
		return n;
	}
};

struct ModelConfig {
	ArchKind    arch = ArchKind::Llama;
	std::string arch_name;

	uint32_t vocab_size    = 0;
	uint32_t n_layers      = 0;
	uint32_t d_model       = 0;
	uint32_t d_ff          = 0;
	uint32_t n_heads       = 0;
	uint32_t n_kv_heads    = 0;
	uint32_t head_dim      = 0;
	uint32_t rotary_dim    = 0;
	uint32_t max_seq_len   = 4096;

	float    rms_eps       = 1e-6f;
	float    rope_theta    = 10000.0f;
	bool     rope_neox     = false; /* true for qwen2 / qwen3 / qwen35 */

	bool     has_qkv_bias         = false;
	bool     has_qk_norm          = false;
	bool     has_attn_output_gate = false; /* qwen35 full-attn gated Q projection */
	bool     tied_embeddings      = false;

	/* Qwen3.5 / Qwen3.6 hybrid Gated DeltaNet fields */
	uint32_t full_attention_interval = 1;
	std::vector<LayerKind> layer_kinds;

	uint32_t ssm_conv_kernel = 4;  /* k=4 causal depthwise conv */
	uint32_t ssm_key_heads   = 0;  /* number of Q/K linear heads (group_count) */
	uint32_t ssm_val_heads   = 0;  /* number of V/output linear heads (time_step_rank) */
	uint32_t ssm_key_dim     = 0;  /* per-head key dim (state_size, e.g. 128) */
	uint32_t ssm_val_dim     = 0;  /* per-head val dim (inner_size / val_heads, e.g. 128) */
	uint32_t ssm_qkv_dim     = 0;  /* 2 * key_heads * key_dim + val_heads * val_dim */
	uint32_t ssm_inner_dim   = 0;  /* val_heads * val_dim */

	LayerKind layer_kind(uint32_t l) const
	{
		if (l < layer_kinds.size())
			return layer_kinds[l];
		return LayerKind::FullAttention;
	}

	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const
	{
		if (layer >= n_layers)
			return 0u;
		if (layer_kind(layer) == LayerKind::FullAttention) {
			return 2u * static_cast<size_t>(n_tokens) *
			       n_kv_heads * head_dim * sizeof(uint16_t);
		}
		const size_t conv_hist = (ssm_conv_kernel > 1u)
					 ? static_cast<size_t>(ssm_conv_kernel - 1u)
					 : 0u;
		const size_t conv_elems = static_cast<size_t>(ssm_qkv_dim) * conv_hist;
		const size_t s_elems = static_cast<size_t>(ssm_val_heads) *
				       ssm_key_dim * ssm_val_dim;
		return (conv_elems + s_elems) * sizeof(float);
	}
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_MODEL_CONFIG_H */
