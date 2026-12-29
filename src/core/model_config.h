/*
 * Cinder Stage 2b.1 / 2b.2: engine/model_config.h
 *
 * Plain-data model configuration, GGUF quantization metadata, tensor
 * descriptors, MoE expert-split wire structures, and Qwen3.5/3.6/3.8
 * (qwen35, qwen35moe, qwen4exp), Inkling 2 (inkling2_loop),
 * DeepSeek-family MLA (deepseek2: DeepSeek-V2/V3/R1, GLM-4.7-Flash,
 * Kimi-K2) and GLM-5.3-Flash (glm5_next: KDA + DSA + generalized mHC)
 * hyperparameters shared across all backends.
 */
#ifndef CINDER_ENGINE_MODEL_CONFIG_H
#define CINDER_ENGINE_MODEL_CONFIG_H

#include "core/audio_config.h"
#include "core/audio_vlm_config.h"
#include "core/kokoro_config.h"
#include "core/orpheus_config.h"
#include "core/parakeet_config.h"
#include "core/tts_config.h"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

enum class ArchKind : uint32_t {
	Llama = 0,
	Qwen2 = 1,
	Qwen3 = 2,
	Qwen35 = 3,
	Qwen35Moe = 4, /* Qwen3.5/3.6-35B-A3B hybrid DeltaNet + FullAttn + MoE */
	Qwen4Exp = 5,  /* Qwen3.8-Flash-Next: mHC + QSA + PLE + MoE + GDN(sigmoid) */
	Inkling2Loop =
		6, /* Inkling 2 Mini: looped core + AttnRes + relative-bias/sink attention + MoE */
	DeepSeekMla =
		7, /* DeepSeek-V2/V3/R1, GLM-4.7-Flash, Kimi-K2: MLA compressed-KV attention + noaux_tc MoE (+ MTP) */
	Glm5Next =
		8, /* GLM-5.3-Flash: KDA linear attention + DSA sparse NoPE MLA + generalized mHC + noaux_tc MoE (+ MTP) */
	Mistral = 9,     /* Mistral / Ministral / Mixtral (dense, SWA, MoE) */
	Gemma = 10,      /* Gemma 1 / Gemma 2 / Gemma 3 text (GeGLU, 4-norm, softcap, SWA) */
	Bert = 11,       /* BERT / RoBERTa / XLM-RoBERTa (BGE-M3, bge-reranker-v2-m3, MiniLM, e5) */
	ModernBert = 12, /* ModernBERT / gte-modernbert / modernbert-reranker */
	Gemma3 = 13,     /* Bidirectional EmbeddingGemma (Gemma 3 backbone) */
	Phi3 = 14,       /* Phi-3 / Phi-4 (fused QKV & gate_up, partial RoPE, LongRoPE) */
	GptOss = 15,  /* OpenAI gpt-oss (attention sinks, softmax-after-top-k MoE, GptOssSwiGlu) */
	Whisper = 16, /* OpenAI Whisper encoder-decoder speech-to-text */
	Llama4 = 17,  /* Meta Llama 4 (iRoPE, chunked attn, temp tuning, weightless QK-norm, MoE) */
	Gemma4 =
		18, /* Google Gemma 4 text (heterogeneous head_dim, k_eq_v, KV sharing, PLE, parallel MoE) */
	Qwen3Tts = 19, /* Qwen3-TTS 12 Hz dual-track talker + speech tokenizer decoder */
	MiniMaxM2 =
		20, /* MiniMax-M2 / M2.5 / M2.7 (full-dim QK-norm, partial RoPE, sigmoid+bias MoE) */
	Cohere =
		21, /* Cohere Command-R / Command-R+ / Command-A (LayerNorm, parallel attn+FFN, logit_scale, SWA+NoPE) */
	Parakeet = 22,   /* NVIDIA Parakeet FastConformer-TDT speech-to-text */
	Kokoro = 23,     /* Kokoro-82M StyleTTS2 + ALBERT + iSTFTNet */
	OrpheusTts = 24, /* Orpheus-3B Llama-3.2 3B + SNAC 24 kHz audio codec */
	NemotronH =
		25, /* NVIDIA Nemotron-H / Nemotron-3 (single-sublayer Mamba-2 + NoPE Attn + ReLU2 MLP/MoE) */
	Lfm2 = 26, /* Liquid AI LFM2 / LFM2.5 / LFM2-MoE (ShortConv + QK-norm GQA + SwiGLU/MoE) */
	GraniteHybrid =
		27, /* IBM Granite 4.0 Hybrid (Mamba-2 + NoPE/RoPE GQA + multipliers + SwiGLU/MoE) */
	Bamba = 28, /* IBM Bamba (Mamba-2 + partial-RoPE GQA + SwiGLU) */
	Gemma3n =
		29, /* Google Gemma 3n text (AltUp, Laurel, MatFormer, Gaussian Top-K, KV sharing, PLE) */
};

/*
 * Declarative per-architecture metadata and capability flags shared across
 * placement planning, CLI diagnostics, and serving endpoints.
 */
struct ArchDescriptor {
	ArchKind arch;
	std::string_view canonical_name;
	bool is_modality;
	bool is_bidirectional_arch;
	bool supports_dual_gpu;
	bool supports_disagg;
	bool supports_prefill_accel;
	bool supports_moe_cache;
};

inline constexpr std::array<ArchDescriptor, 30> kArchDescriptors = {{
	{ArchKind::Llama, "llama", false, false, true, true, true, true},
	{ArchKind::Qwen2, "qwen2", false, false, true, true, true, true},
	{ArchKind::Qwen3, "qwen3", false, false, true, true, true, true},
	{ArchKind::Qwen35, "qwen35", false, false, true, true, true, true},
	{ArchKind::Qwen35Moe, "qwen35moe", false, false, true, true, true, true},
	{ArchKind::Qwen4Exp, "qwen4exp", false, false, true, true, true, false},
	{ArchKind::Inkling2Loop, "inkling2_loop", false, false, true, false, false, false},
	{ArchKind::DeepSeekMla, "deepseek2", false, false, true, true, true, true},
	{ArchKind::Glm5Next, "glm5_next", false, false, true, true, true, false},
	{ArchKind::Mistral, "mistral", false, false, true, true, true, true},
	{ArchKind::Gemma, "gemma", false, false, true, true, true, true},
	{ArchKind::Bert, "bert", false, true, false, false, false, false},
	{ArchKind::ModernBert, "modernbert", false, true, false, false, false, false},
	{ArchKind::Gemma3, "gemma3", false, true, false, false, false, false},
	{ArchKind::Phi3, "phi3", false, false, true, true, true, true},
	{ArchKind::GptOss, "gpt-oss", false, false, true, true, true, true},
	{ArchKind::Whisper, "whisper", true, false, false, false, false, false},
	{ArchKind::Llama4, "llama4", false, false, true, true, true, true},
	{ArchKind::Gemma4, "gemma4", false, false, true, true, true, true},
	{ArchKind::Qwen3Tts, "qwen3_tts", true, false, false, false, false, false},
	{ArchKind::MiniMaxM2, "minimax_m2", false, false, true, true, true, true},
	{ArchKind::Cohere, "cohere", false, false, true, true, true, true},
	{ArchKind::Parakeet, "parakeet", true, false, false, false, false, false},
	{ArchKind::Kokoro, "kokoro", true, false, false, false, false, false},
	{ArchKind::OrpheusTts, "orpheus_tts", false, false, true, false, true, false},
	{ArchKind::NemotronH, "nemotron_h", false, false, true, true, true, false},
	{ArchKind::Lfm2, "lfm2", false, false, true, true, true, true},
	{ArchKind::GraniteHybrid, "granitehybrid", false, false, true, true, true, true},
	{ArchKind::Bamba, "bamba", false, false, true, true, true, true},
	{ArchKind::Gemma3n, "gemma3n", false, false, true, true, true, true},
}};

inline constexpr ArchDescriptor kUnknownArchDescriptor{
	static_cast<ArchKind>(0xFFFFFFFFu), "unknown", false, false, false, false, false, false,
};

static_assert(kArchDescriptors.size() == static_cast<size_t>(ArchKind::Gemma3n) + 1u,
              "kArchDescriptors must cover every ArchKind enumerator");

constexpr bool arch_descriptors_are_valid()
{
	for (size_t i = 0u; i < kArchDescriptors.size(); ++i) {
		const ArchDescriptor &d = kArchDescriptors[i];
		if (static_cast<size_t>(d.arch) != i || d.canonical_name.empty())
			return false;
		if (d.supports_dual_gpu != (!d.is_modality && !d.is_bidirectional_arch))
			return false;
	}
	return true;
}

static_assert(arch_descriptors_are_valid(),
              "kArchDescriptors entries must be indexed by ArchKind value");

inline constexpr const ArchDescriptor &arch_descriptor(ArchKind arch)
{
	const size_t idx = static_cast<size_t>(arch);
	return (idx < kArchDescriptors.size()) ? kArchDescriptors[idx] : kUnknownArchDescriptor;
}

enum class FfnActivation : uint8_t {
	SwiGlu = 0,     /* silu(gate) * up (default for decoders) */
	GeGluTanh = 1,  /* gelu_tanh(gate) * up (Gemma 1/2/3, EmbeddingGemma) */
	GeluExact = 2,  /* 0.5 * x * (1 + erf(x / sqrt(2))) — 2-matrix BERT/XLM-R */
	GeluTanh = 3,   /* 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
	GeGluExact = 4, /* gelu_exact(gate) * up — ModernBERT */
	GptOssSwiGlu =
		5, /* (g' / (1 + exp(-alpha * g'))) * (u' + up_bias), g'=min(g,L), u'=clamp(u,-L,L) */
	ReLU2 = 6, /* max(up, 0)^2 — 2-matrix non-gated squared ReLU (Nemotron-H MLP & MoE) */
};

/* True for 2-matrix non-gated FFN activations (up -> act -> down, no gate projection). */
inline bool ffn_activation_is_non_gated(FfnActivation a)
{
	return a == FfnActivation::GeluExact || a == FfnActivation::GeluTanh ||
	       a == FfnActivation::ReLU2;
}

enum class LayerKind : uint32_t {
	FullAttention = 0,
	LinearAttention = 1,    /* Qwen3.5 / Qwen3.6 / Qwen3.8 Gated DeltaNet */
	KdaLinearAttention = 2, /* GLM-5.3 Kimi Delta Attention: per-key-channel decay delta rule */
	DsaMla = 3,    /* GLM-5.3 DeepSeek Sparse Attention over compressed latent MLA rows */
	Mamba2 = 4,    /* Mamba-2 selective state-space mixer (Nemotron-H, Granite 4, Bamba) */
	ShortConv = 5, /* LFM2 / LFM2.5 gated causal depthwise short convolution */
	MlpOnly = 6,   /* Single-sublayer dense FFN block (Nemotron-H mlp, zero state) */
	MoeOnly = 7,   /* Single-sublayer MoE block (Nemotron-H moe, zero state) */
};

/* Layer kinds that own a paged per-token attention cache (latent rows for MLA). */
inline bool layer_kind_has_kv(LayerKind k)
{
	return k == LayerKind::FullAttention || k == LayerKind::DsaMla;
}

/* Layer kinds that own a fixed-size recurrent state (conv history and/or SSM matrix). */
inline bool layer_kind_is_recurrent(LayerKind k)
{
	return k == LayerKind::LinearAttention || k == LayerKind::KdaLinearAttention ||
	       k == LayerKind::Mamba2 || k == LayerKind::ShortConv;
}

/* Single-sublayer FFN-only blocks with neither KV cache nor recurrent state. */
inline bool layer_kind_is_ffn_only(LayerKind k)
{
	return k == LayerKind::MlpOnly || k == LayerKind::MoeOnly;
}

/* Matches upstream ggml_type numeric IDs in GGUF v2/v3 */
enum class GgmlType : uint32_t {
	F32         = 0,
	F16         = 1,
	Q4_0        = 2,
	Q4_1        = 3,  /* 32-element block, 20 B */
	Q5_0        = 6,
	Q5_1        = 7,
	Q8_0        = 8,
	Q2_K        = 10, /* 256-element super-block, 84 B */
	Q3_K        = 11, /* 256-element super-block, 110 B */
	Q4_K        = 12,
	Q5_K        = 13,
	Q6_K        = 14,
	IQ2_XXS     = 16, /* 256-element super-block, 66 B */
	IQ2_XS      = 17, /* 256-element super-block, 74 B */
	IQ3_XXS     = 18, /* 256-element super-block, 98 B */
	IQ1_S       = 19, /* 256-element super-block, 50 B */
	IQ4_NL      = 20, /* Used on qwen4exp lazy-gathered PLE table */
	IQ3_S       = 21, /* 256-element super-block, 110 B */
	IQ2_S       = 22, /* 256-element super-block, 82 B */
	IQ4_XS      = 23, /* 256-element super-block, 136 B */
	IQ1_M       = 29, /* 256-element super-block, 56 B */
	BF16        = 30,
	TQ1_0       = 34, /* 256-element ternary super-block, 54 B */
	TQ2_0       = 35, /* 256-element ternary super-block, 66 B */
	MXFP4       = 39, /* Upstream ggml MXFP4: 32-element block, 1 E8M0 scale + 16 B split-half E2M1 nibbles */
	NVFP4       = 40, /* Upstream ggml NVFP4: 64-element blocks, 4 UE4M3 sub-block scales + 32 B E2M1 nibbles */
	Unknown     = 0xFFFFFFFFu,
};

inline uint32_t ggml_block_size(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:
	case GgmlType::F16:
	case GgmlType::BF16:        return 1u;
	case GgmlType::Q4_0:
	case GgmlType::Q4_1:
	case GgmlType::Q5_0:
	case GgmlType::Q5_1:
	case GgmlType::Q8_0:
	case GgmlType::IQ4_NL:
	case GgmlType::MXFP4:       return 32u;
	case GgmlType::Q2_K:
	case GgmlType::Q3_K:
	case GgmlType::Q4_K:
	case GgmlType::Q5_K:
	case GgmlType::Q6_K:
	case GgmlType::IQ2_XXS:
	case GgmlType::IQ2_XS:
	case GgmlType::IQ3_XXS:
	case GgmlType::IQ1_S:
	case GgmlType::IQ3_S:
	case GgmlType::IQ2_S:
	case GgmlType::IQ4_XS:
	case GgmlType::IQ1_M:
	case GgmlType::TQ1_0:
	case GgmlType::TQ2_0:       return 256u;
	case GgmlType::NVFP4:       return 64u;
	default:                    return 0u;
	}
}

inline size_t ggml_type_size(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:         return 4u;
	case GgmlType::F16:         return 2u;
	case GgmlType::BF16:        return 2u;
	case GgmlType::Q4_0:        return 18u;  /* fp16 d + 16 B nibbles */
	case GgmlType::Q4_1:        return 20u;  /* fp16 d, m + 16 B nibbles */
	case GgmlType::Q5_0:        return 22u;  /* fp16 d + 4 B qh + 16 B qs */
	case GgmlType::Q5_1:        return 24u;  /* fp16 d, m + 4 B qh + 16 B qs */
	case GgmlType::Q8_0:        return 34u;  /* fp16 d + 32 B int8 */
	case GgmlType::Q2_K:        return 84u;  /* 16 B 4-bit scale/min pairs + 64 B 2-bit quants + fp16 d, dmin */
	case GgmlType::Q3_K:        return 110u; /* 32 B high bits + 64 B low 2 bits + 12 B 6-bit scales + fp16 d */
	case GgmlType::Q4_K:        return 144u; /* fp16 d, dmin + 12 B scales + 128 B qs */
	case GgmlType::Q5_K:        return 176u; /* fp16 d, dmin + 12 B scales + 32 B qh + 128 B qs */
	case GgmlType::Q6_K:        return 210u; /* 128 B ql + 64 B qh + 16 B scales + fp16 d */
	case GgmlType::IQ2_XXS:     return 66u;  /* fp16 d + 64 B grid indices, signs, and scales */
	case GgmlType::IQ2_XS:      return 74u;  /* fp16 d + 64 B grid indices and signs + 8 B scales */
	case GgmlType::IQ3_XXS:     return 98u;  /* fp16 d + 64 B grid indices + 32 B scales and signs */
	case GgmlType::IQ1_S:       return 50u;  /* fp16 d + 32 B qs + 16 B qh */
	case GgmlType::IQ4_NL:      return 18u;  /* fp16 d + 16 B nibbles (16-entry non-linear LUT) */
	case GgmlType::IQ3_S:       return 110u; /* fp16 d + 64 B qs + 8 B qh + 32 B signs + 4 B scales */
	case GgmlType::IQ2_S:       return 82u;  /* fp16 d + 64 B qs/signs + 8 B qh + 8 B scales */
	case GgmlType::IQ4_XS:      return 136u; /* fp16 d + u16 scales_h + 4 B scales_l + 128 B nibbles */
	case GgmlType::IQ1_M:       return 56u;  /* 32 B qs + 16 B qh + 8 B packed scales and fp16 d */
	case GgmlType::TQ1_0:       return 54u;  /* 48 B base-3 qs + 4 B qh + fp16 d */
	case GgmlType::TQ2_0:       return 66u;  /* 64 B 2-bit ternary qs + fp16 d */
	case GgmlType::MXFP4:       return 17u;  /* 1 B E8M0 scale + 16 B split-half E2M1 nibbles */
	case GgmlType::NVFP4:       return 36u;  /* 4 B UE4M3 scales (one per 16 elements) + 32 B E2M1 nibbles */
	default:                    return 0u;
	}
}

inline bool ggml_type_supported(GgmlType t)
{
	switch (t) {
	case GgmlType::F32:
	case GgmlType::F16:
	case GgmlType::BF16:
	case GgmlType::Q4_0:
	case GgmlType::Q4_1:
	case GgmlType::Q5_0:
	case GgmlType::Q5_1:
	case GgmlType::Q8_0:
	case GgmlType::Q2_K:
	case GgmlType::Q3_K:
	case GgmlType::Q4_K:
	case GgmlType::Q5_K:
	case GgmlType::Q6_K:
	case GgmlType::IQ2_XXS:
	case GgmlType::IQ2_XS:
	case GgmlType::IQ3_XXS:
	case GgmlType::IQ1_S:
	case GgmlType::IQ4_NL:
	case GgmlType::IQ3_S:
	case GgmlType::IQ2_S:
	case GgmlType::IQ4_XS:
	case GgmlType::IQ1_M:
	case GgmlType::TQ1_0:
	case GgmlType::TQ2_0:
	case GgmlType::MXFP4:
	case GgmlType::NVFP4:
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

inline constexpr uint32_t kMaxWeightPlanes = 4u;

enum class WeightFormat : uint32_t {
	GgmlBlock =
		0, /* 1-2 plane 1D GGML block layout (26 types + optional F32 companion .scale plane) */
	MlxAffine = 1, /* 3-plane native MLX affine: [0]=U32 weight, [1]=scales, [2]=biases */
	Fp8Block2D =
		2, /* 2-plane native FP8 E4M3FN: [0]=F8E4M3 weights, [1]=Tiled2D/OutputVec/InputVec float scales */
	Exl3 = 3, /* 3-plane native EXL3: [0]=I16 trellis OpaqueBlob, [1]=suh InputVec, [2]=svh OutputVec/Tiled2D */
	Fp4 = 4, /* 2-4 plane native FP4 E2M1 (NVFP4 block-16 F8E4M3 + F32 scales / MXFP4 block-32 E8M0) */
	Fitq = 5, /* 2-4 plane native FITQ v1.0 (packed/plain8/int8row/packedrow + s_row + opt sign_in/out_signs) */
	AwqGptq =
		6, /* 2-4 plane native AutoAWQ (gemm/gemv) & AutoGPTQ/GPTQModel (4/8-bit, opt qzeros & g_idx) */
	Unknown = 0xFFFFFFFFu,
};

enum class PlaneDtype : uint8_t {
	Unknown = 0,
	F32 = 1,
	F16 = 2,
	BF16 = 3,
	U32 = 4,
	I32 = 5,
	U8 = 6,
	RawBlock = 7, /* packed GGML block bytes */
	F8E4M3 = 8,   /* IEEE/OCP FP8 E4M3FN (finite + NaN, bias 7, max 448.0) */
	I16 = 9,      /* Signed 16-bit integer (EXL3 trellis words / legacy packed signs) */
	E8M0 = 10,    /* OCP MX E8M0 biased-127 power-of-two scale (1 byte; 0xFF = NaN) */
	I64 = 11,     /* Signed 64-bit integer (e.g., EAGLE-3 d2t vocab offset table) */
	Bool = 12,    /* 1-byte boolean mask (e.g., EAGLE-3 t2d vocab mask) */
};

/*
 * Describes how a WeightPlane's bytes map to logical matrix dimensions [R, K]
 * (and expert index E for 3D MoE tensors), enabling both 1D row-strided formats
 * (GGML, MLX) and 2D tiled / auxiliary-vector formats (e.g., EXL3 trellis +
 * suh/svh Hadamard vectors, FP8 2D block scales, ParoQuant rotations).
 */
enum class PlaneLayout : uint8_t {
	RowMajor   = 0, /* 1D row-strided [R, row_bytes] */
	Tiled2D    = 1, /* 2D tile-packed [ceil(R / tile_r), K / tile_k]; row_bytes = bytes per tile_r strip */
	InputVec   = 2, /* 1D per-input-feature auxiliary vector [K]; invariant under output-row splits */
	OutputVec  = 3, /* 1D per-output-row auxiliary vector [R]; row_bytes = bytes per output row */
	OpaqueBlob = 4, /* Format-owned whole-tensor or per-expert blob of exact plane.nbytes / expert_stride */
};

inline size_t plane_dtype_bytes(PlaneDtype dt)
{
	switch (dt) {
	case PlaneDtype::F32:    return 4u;
	case PlaneDtype::F16:    return 2u;
	case PlaneDtype::BF16:   return 2u;
	case PlaneDtype::U32:    return 4u;
	case PlaneDtype::I32:    return 4u;
	case PlaneDtype::U8:     return 1u;
	case PlaneDtype::F8E4M3: return 1u;
	case PlaneDtype::I16:    return 2u;
	case PlaneDtype::E8M0:   return 1u;
	case PlaneDtype::I64:    return 8u;
	case PlaneDtype::Bool:   return 1u;
	default:                 return 0u;
	}
}

inline bool plane_dtype_is_float(PlaneDtype dt)
{
	return dt == PlaneDtype::F32 || dt == PlaneDtype::F16 || dt == PlaneDtype::BF16;
}

inline bool plane_dtype_is_fp8_scale(PlaneDtype dt)
{
	return plane_dtype_is_float(dt) || dt == PlaneDtype::E8M0;
}

struct WeightPlane {
	const uint8_t *data           = nullptr;
	size_t         nbytes         = 0u;
	uint32_t       row_bytes      = 0u;
	uint64_t       expert_stride  = 0u;
	PlaneDtype     dtype          = PlaneDtype::Unknown;
	PlaneLayout    layout         = PlaneLayout::RowMajor;
	uint16_t       tile_r         = 1u; /* Output-row tile height (Tiled2D); 1 for RowMajor/OutputVec */
	uint16_t       tile_k         = 1u; /* Input-col tile width (Tiled2D); 1 for RowMajor */
	uint16_t       tile_row_phase = 0u; /* Row phase within first tile_r strip (Tiled2D); 0 for unsplit/non-Tiled2D */
};

struct WeightBundle {
	WeightFormat format         = WeightFormat::GgmlBlock;
	GgmlType     ggml_type      = GgmlType::Unknown;
	uint32_t     n_planes       = 0u;
	uint32_t     bits           = 0u;
	uint32_t     group_size     = 0u;
	uint32_t     format_flags   = 0u;          /* Format-defined bitflags (e.g., codebook / rotation mode) */
	uint64_t     format_meta[2] = {0u, 0u};    /* Format-defined scalar parameters (e.g., mcg / mul1) */
	bool         materialized   = true;
	WeightPlane  planes[kMaxWeightPlanes]{};
};

struct TensorView {
	std::string    name;
	WeightFormat   format = WeightFormat::GgmlBlock;
	GgmlType       type   = GgmlType::Unknown;
	uint32_t       ndims  = 0;
	uint64_t       dims[4] = {1, 1, 1, 1}; /* GGML order: dims[0] is innermost / row width */
	const uint8_t *data   = nullptr;
	size_t         nbytes = 0;
	WeightBundle   bundle{};

	uint64_t nelements() const
	{
		uint64_t n = 1;
		for (uint32_t i = 0; i < ndims && i < 4; i++)
			n *= dims[i];
		return n;
	}

	uint64_t total_nbytes() const
	{
		if (bundle.n_planes > 0u) {
			uint64_t sum = 0u;
			const uint32_t np = (bundle.n_planes < kMaxWeightPlanes)
						    ? bundle.n_planes
						    : kMaxWeightPlanes;
			for (uint32_t p = 0u; p < np; p++) {
				const uint64_t pn = static_cast<uint64_t>(bundle.planes[p].nbytes);
				if (pn > UINT64_MAX - sum)
					return UINT64_MAX;
				sum += pn;
			}
			return sum;
		}
		return static_cast<uint64_t>(nbytes);
	}
};

/*
 * Policy for evaluating or streaming uncached MoE routed experts when GPU expert
 * caching is active (ExpertSlice::cache_slots > 0).
 */
enum class MoeColdTier : uint32_t {
	Auto = 0, /* Metal: GpuStream; discrete HIP/CUDA: CPU-cold for n_tokens==1 below promote_threshold */
	GpuStream = 1, /* Always stream missing experts into GPU cache slots */
	Cpu = 2,       /* Always evaluate cold misses on host CPU without evicting GPU slots */
};

inline const char *moe_cold_tier_name(MoeColdTier t)
{
	switch (t) {
	case MoeColdTier::Auto:
		return "auto";
	case MoeColdTier::GpuStream:
		return "gpu-stream";
	case MoeColdTier::Cpu:
		return "cpu";
	}
	return "auto";
}

/*
 * ExpertSlice controls MoE routed-expert ownership during load_model().
 * Defaults preserve full Stage 2b.1 behavior (all experts loaded on backend).
 */
struct ExpertSlice {
	uint32_t exp_start = 0u;
	uint32_t exp_end = 0xFFFFFFFFu;
	bool experts_only = false; /* Worker GPU holds ONLY routed experts [exp_start, exp_end) */
	bool load_mtp = false;     /* Also load nextn MTP draft block if present */
	uint32_t cache_slots = 0u; /* 0 = fully resident; 1..n_local-1 = per-layer GPU LRU cache */
	MoeColdTier cold_tier = MoeColdTier::Auto;
	uint32_t promote_threshold =
		2u; /* Auto discrete decode hit threshold before VRAM promotion */
};

/* Lightweight calibration summary passed into zero-GPU model_fit placement planning. */
struct FitCalibrationHint {
	bool valid = false;
	double metal_peak_gflops = 0.0;     /* max measured Metal MPP/WMMA GEMM GFLOPS */
	double hip_peak_gflops = 0.0;       /* max measured HIP GEMM GFLOPS */
	double metal_mem_bw_gbps = 0.0;     /* measured Metal memory bandwidth (GB/s) */
	double hip_vram_bw_gbps = 0.0;      /* measured HIP VRAM bandwidth (GB/s) */
	double tb5_rtt_us = 0.0;            /* measured TB5 ring RTT (microseconds) */
	uint32_t pd_min_prompt_tokens = 0u; /* 0 = uncalibrated; else [64, 4096] */
};

struct LayerSplitPipeStats {
	bool enabled = false;
	uint64_t microbatch_steps = 0u; /* LayerSplit decode steps run via 2-micro-batch overlap */
	uint64_t solo_attempts = 0u;    /* Solo speculative primary lookaheads launched */
	uint64_t solo_hits = 0u;        /* Lookahead matched secondary sample -> primary skipped */
	uint64_t solo_misses = 0u;      /* Lookahead mismatched secondary sample */
	uint64_t solo_rollbacks =
		0u; /* Primary KV/recurrent rollbacks (miss, EOS, cancel, interrupt) */
};

struct MoeCacheStats {
	bool enabled = false;
	MoeColdTier cold_tier = MoeColdTier::Auto;
	uint32_t slots_per_layer = 0u;
	uint32_t total_local_experts = 0u;
	uint32_t n_cached_layers = 0u;
	uint64_t cache_vram_bytes = 0u;
	uint64_t hits = 0u;
	uint64_t misses = 0u;
	uint64_t evictions = 0u;
	uint64_t cpu_cold_evals = 0u;
	uint64_t stream_bytes = 0u;
	uint64_t waves_total = 0u;
};

/*
 * Fixed-layout routing packet stored at route_offset inside a Stage 2a
 * zero-copy shared slot for ExecMode::ExpertSplit.
 * Immediately followed in memory by:
 *   int32_t expert_ids[n_tokens * top_k]
 *   float   expert_weights[n_tokens * top_k]
 */
struct MoeRouteHeader {
	uint32_t n_tokens        = 0u;
	uint32_t top_k           = 0u;
	uint32_t n_active_remote = 0u;
	uint32_t reserved        = 0u;
};

/*
 * Inkling 2 (inkling2_loop) looped-transformer hyperparameters.
 *
 * Physical layers [0, loop_start) run once (prelude), [loop_start, loop_end)
 * run loop_passes times with shared weights (core), and [loop_end, n_layers)
 * run once (coda). Every execution of a physical layer is one "visit"; each
 * visit owns its own KV cache and short-convolution state. Position enters
 * only through the clipped relative bias (no RoPE).
 */
struct Inkling2Params {
	uint32_t vocab_padded        = 0u;   /* token_embd / lm_head rows (>= ModelConfig::vocab_size) */
	uint32_t loop_start          = 0u;   /* first looped physical layer */
	uint32_t loop_end            = 0u;   /* one past the last looped physical layer */
	uint32_t loop_passes         = 1u;
	uint32_t loop_gate_rank      = 0u;   /* rank of the cross-pass message controllers */
	uint32_t attn_res_block      = 0u;   /* layers per attention-residual block */
	uint32_t sliding_window      = 0u;   /* local window (tokens) of sliding layers */
	std::vector<uint8_t> swa_layers;     /* per physical layer: 1 = sliding window, 0 = full */
	uint32_t rel_dim             = 0u;   /* relative-state channels per head */
	uint32_t rel_extent          = 0u;   /* relative-bias extent of full-attention layers */
	uint32_t shortconv_kernel    = 0u;   /* causal short-convolution taps */
	uint32_t log_scale_floor     = 0u;   /* tau = 1 + alpha * ln(max(1, (pos + 1) / floor)) */
	float    log_scale_alpha     = 0.0f;
	float    qk_clip             = 0.0f; /* max L2 norm of each Q / K head vector */
	float    rel_clip            = 0.0f; /* max L2 norm of each relative-state head vector */
	float    situ_beta           = 0.0f; /* expert gate softcap */
	float    situ_linear_beta    = 0.0f; /* expert up softcap */
	float    final_logit_softcap = 0.0f;

	bool     is_swa(uint32_t layer) const
	{
		return layer < swa_layers.size() && swa_layers[layer] != 0u;
	}
	uint32_t loop_layers() const { return loop_end - loop_start; }
	/* Visits per token: n_layers + (loop_passes - 1) * loop_layers() */
	uint32_t n_visits(uint32_t n_layers) const
	{
		return n_layers + (loop_passes - 1u) * loop_layers();
	}
};

/*
 * Multi-head Latent Attention (arch == ArchKind::DeepSeekMla).
 *
 * Every attention layer caches ONE compressed row per token, [c_kv | k_pe]
 * (kv_lora_rank + rope_dim() elements), instead of per-head K/V. Per-head keys
 * and values are recovered through the kv_b projection:
 *     k_nope[h] = W_UK[h] c_kv   (qk_nope_head_dim)
 *     v[h]      = W_UV[h] c_kv   (v_head_dim)
 * The q / k head dimension is qk_nope_head_dim + rope_dim().
 */
struct MlaParams {
	uint32_t q_lora_rank      = 0u;      /* 0: direct Q projection (DeepSeek-V2-Lite) */
	uint32_t kv_lora_rank     = 0u;
	uint32_t qk_nope_head_dim = 0u;
	uint32_t qk_rope_head_dim = 0u;
	uint32_t v_head_dim       = 0u;
	bool     mla_use_nope     = false;   /* NoPE: no positional q_pe / k_pe branch at all */
	bool     rope_interleave  = true;    /* true: pairs (2i, 2i+1); false: NeoX split-half pairs (i, i + rope/2) */
	float    attn_scale       = 0.0f;    /* final softmax scale: yarn_mscale^2 / sqrt(qk_head_dim()) */

	/* YaRN extension of the RoPE branch (rope_yarn_factor <= 1 keeps plain RoPE). */
	float    rope_yarn_factor    = 1.0f;
	uint32_t rope_yarn_orig_ctx  = 0u;
	float    rope_yarn_beta_fast = 32.0f;
	float    rope_yarn_beta_slow = 1.0f;
	float    rope_yarn_mscale    = 1.0f; /* cos/sin magnitude: yarn_mscale(mscale) / yarn_mscale(mscale_all_dim) */

	/* Positional width actually present in q_pe / k_pe (0 when mla_use_nope). */
	uint32_t rope_dim() const { return mla_use_nope ? 0u : qk_rope_head_dim; }
	uint32_t qk_head_dim() const { return qk_nope_head_dim + rope_dim(); }
	/* Elements of one compressed KV row: kv_lora_rank + (mla_use_nope ? 0 : qk_rope_head_dim). */
	uint32_t kv_row_elems() const { return kv_lora_rank + rope_dim(); }
};

/* Which hyper-connection mixing a model with hc_mult > 1 uses. */
enum class MhcVariant : uint8_t {
	Qwen4Exp = 0, /* low-rank dynamic mixing plus a learned static residual (qwen4exp) */
	Glm5Next = 1, /* RMS-normalized flat projection (fn / base / scale) with a Sinkhorn residual mix (glm5_next) */
};

/*
 * Kimi Delta Attention (GLM-5.3 linear-attention layers). Per head the state is a
 * [head_dim (value)][head_dim (key)] matrix updated by a delta rule whose decay is a
 * per-key-channel gate; q / k / v pass through a causal depthwise convolution first.
 */
struct KdaParams {
	uint32_t num_heads        = 0u;
	uint32_t head_dim         = 0u;
	uint32_t conv_kernel      = 4u;
	float    gate_lower_bound = -5.0f; /* log-decay = lower_bound * sigmoid(...), so decay >= exp(lower_bound) */

	/* Width of each q / k / v projection. */
	uint32_t width() const { return num_heads * head_dim; }
	/* Raw inputs the causal convolution carries between calls (per channel). */
	uint32_t conv_hist() const { return conv_kernel > 1u ? conv_kernel - 1u : 0u; }
	/* FP32 elements of the q | k | v convolution history: [3 * width][conv_hist]. */
	size_t conv_state_elems() const { return static_cast<size_t>(3u) * width() * conv_hist(); }
	/* FP32 elements of the delta-rule state: [num_heads][head_dim (value)][head_dim (key)]. */
	size_t delta_state_elems() const { return static_cast<size_t>(num_heads) * head_dim * head_dim; }
};

/*
 * DeepSeek Sparse Attention indexer (GLM-5.3 attention layers). Keys are pooled in blocks of
 * `kpool` tokens (a per-channel softmax over learned gates); each query scores the pooled
 * blocks with a small multi-head ReLU dot product and attends the `topk` best tokens' worth
 * of blocks plus the tokens of its still-incomplete tail block.
 */
struct DsaIndexerParams {
	uint32_t n_heads            = 0u;
	uint32_t head_dim           = 0u;
	uint32_t kpool              = 4u;
	uint32_t topk               = 2048u;   /* tokens: topk / kpool blocks are selected */
	bool     always_select_tail = true;
	bool     compress           = true;
	bool     rope_interleave    = true;
	bool     share_for_mtp      = true;
};

/* GLM-5.3-Flash (arch == ArchKind::Glm5Next) parameters beyond the shared MLA / MoE fields. */
struct Glm5Params {
	KdaParams        kda;
	DsaIndexerParams dsa;
	uint32_t         sinkhorn_iters = 20u; /* generalized mHC Sinkhorn-Knopp iterations */
	float            hc_eps         = 1e-6f;
};

/* Generalized RoPE frequency scaling parameters (Standard / Linear / Llama 3 / YaRN / LongRoPE / Proportional). */
enum class RopeScalingType : uint8_t {
	None = 0,
	Linear = 1,
	Llama3 = 2,
	Yarn = 3,
	LongRope = 4,
	Proportional = 5, /* Gemma 4: rotate first floor(p * d / 2) pairs with denom d, zero tail */
};

struct RopeScalingParams {
	RopeScalingType type = RopeScalingType::None;
	float factor = 1.0f;
	uint32_t orig_ctx = 0u;        /* original_max_position_embeddings */
	float low_freq_factor = 1.0f;  /* Llama 3 */
	float high_freq_factor = 4.0f; /* Llama 3 */
	float beta_fast = 32.0f;       /* YaRN */
	float beta_slow = 1.0f;        /* YaRN */
	float mscale = 1.0f;           /* YaRN mscale */
	float mscale_all_dim = 0.0f;   /* YaRN mscale_all_dim (0 = omitted) */
	float attention_factor = 0.0f; /* Explicit cos/sin magnitude override (> 0 wins) */
	std::vector<float> short_factors; /* LongRoPE short-context factors [rotary_dim / 2] */
	std::vector<float> long_factors;  /* LongRoPE long-context factors [rotary_dim / 2] */
	uint32_t longrope_max_pos = 0u;   /* LongRoPE checkpoint max_position_embeddings */
	float partial_rotary_factor = 1.0f; /* Proportional RoPE: fraction of pairs rotated */
	std::vector<float>
		rope_freqs_factors; /* Optional GGUF rope_freqs.weight divisors [d / 2] */
};

enum class ModelTask : uint8_t {
	Generation =
		0, /* Standard causal LM (chat/completions; also supports causal embeddings & rerank) */
	Embedding =
		1, /* Dedicated embedding model (bidirectional encoder or headless causal embedder) */
	CrossEncoderRerank = 2, /* Bidirectional cross-encoder with sequence classification head */
	CausalRerank = 3,       /* Causal LM configured as yes/no reranker (e.g. Qwen3-Reranker) */
	SpeechToText = 4,       /* Dedicated Whisper speech-to-text model */
	TextToSpeech = 5,       /* Dedicated Qwen3-TTS text-to-speech model */
};

/* How embed_sequence() pools the per-token final hidden states into one vector. */
enum class EmbedPoolMode : uint32_t {
	Mean = 0u,      /* average over every input token */
	LastToken = 1u, /* the final token's hidden state */
	Cls = 2u,       /* first token ([CLS] / <s>) hidden state */
	Auto = 3u,      /* resolve to cfg.encoder.default_pool */
};

enum class StDenseActivation : uint8_t {
	Identity = 0,
	Tanh = 1,
	Gelu = 2,
	Relu = 3,
};

struct StDenseLayerSpec {
	uint32_t in_features = 0u;
	uint32_t out_features = 0u;
	bool has_bias = false;
	StDenseActivation activation = StDenseActivation::Identity;
};

enum class ClassifierHeadKind : uint8_t {
	None = 0,
	BertPooler = 1, /* pooler.dense(h[0]) -> tanh -> classifier */
	Roberta = 2,    /* classifier.dense(h[0]) -> tanh -> classifier.out_proj */
	ModernBert = 3, /* head.dense(pool) -> gelu -> head.norm -> classifier */
	Linear = 4,     /* direct linear(pool) -> logit(s) (e.g. GGUF cls.weight/bias) */
};

struct EncoderParams {
	ModelTask task = ModelTask::Generation;
	bool bidirectional = false;
	bool use_layer_norm = false; /* true: LayerNorm; false: RMSNorm */
	bool norm_has_bias = false;  /* true: BERT/XLM-R; false: ModernBERT/RMSNorm */
	bool post_norm = false;      /* true: BERT/XLM-R x = norm(x + sublayer(x)) */
	bool has_post_sublayer_norm =
		false; /* true: Gemma 3 x += post_norm(sublayer(pre_norm(x))) */
	bool skip_layer0_attn_norm = false; /* true: ModernBERT layer 0 identity attn_norm */
	FfnActivation ffn_act = FfnActivation::SwiGlu;
	bool use_rope = true;             /* false for BERT/XLM-R */
	bool has_pos_embd = false;        /* true for BERT/XLM-R */
	bool has_token_type_embd = false; /* true when type_vocab_size > 0 and tensor present */
	bool has_embd_norm = false;       /* true for BERT/XLM-R/ModernBERT */
	uint32_t pos_embd_offset = 0u;    /* pad_token_id + 1 for RoBERTa/XLM-R; 0 for BERT */
	uint32_t type_vocab_size = 0u;
	uint32_t max_pos_embeddings = 0u; /* rows of position_embeddings table */
	float embed_scale = 1.0f;         /* sqrt(d_model) for EmbeddingGemma */
	float attn_scale_override = 0.0f; /* >0: 1/sqrt(query_pre_attn_scalar) */
	bool swa_inclusive_half =
		false; /* true: |q-k| <= w/2 (ModernBERT & EmbeddingGemma); false: |q-k| < w */
	bool is_roberta_framing =
		false; /* true: <s> q </s></s> d </s>; false: [CLS] q [SEP] d [SEP] */
	bool append_eos_for_embed = false; /* true: Qwen3-Embedding */
	EmbedPoolMode default_pool = EmbedPoolMode::Mean;
	bool normalize_embeddings = true;
	ClassifierHeadKind classifier_kind = ClassifierHeadKind::None;
	uint32_t num_labels = 0u;
	std::vector<StDenseLayerSpec>
		st_dense_layers; /* SentenceTransformers 2_Dense / 3_Dense stack */
};

/* 3D Multimodal RoPE (Qwen2-VL / Qwen3-VL / Qwen3.5 / Qwen3.6 / Qwen3.8 / Qwen4). */
struct MropeParams {
	bool     enabled     = false;
	bool     interleaved = false; /* true: Qwen3.5/3.6/3.8/4 interleaved; false: contiguous */
	uint32_t section[3]  = {0u, 0u, 0u}; /* rotary pairs assigned to (T, H, W) */
};

struct ModelConfig {
	ArchKind    arch = ArchKind::Llama;
	std::string arch_name;

	uint32_t vocab_size    = 0;
	uint32_t n_layers      = 0; /* Trunk decoder layers (excludes MTP nextn blocks) */
	uint32_t n_mtp_layers  = 0; /* Number of nextn MTP layers (e.g. 1 in Qwen3.6-MTP) */
	uint32_t d_model       = 0;
	uint32_t d_ff          = 0;
	uint32_t n_heads       = 0;
	uint32_t n_kv_heads    = 0;
	uint32_t head_dim      = 0;
	uint32_t rotary_dim    = 0;
	uint32_t max_seq_len   = 4096;

	float    rms_eps       = 1e-6f;
	float    rope_theta    = 10000.0f;
	bool     rope_neox     = false; /* true for qwen2 / qwen3 / qwen35 / qwen35moe / qwen4exp */
	RopeScalingParams rope_scaling{};
	float rope_theta_local = 0.0f; /* > 0: unscaled RoPE base freq for SWA layers */
	MropeParams mrope{};
	int32_t     image_token_id        = -1;
	int32_t     vision_start_token_id = -1;
	int32_t     vision_end_token_id   = -1;

	/* Generalized per-layer Sliding Window Attention (0 = full causal attention) */
	uint32_t sliding_window = 0u;                /* Default window for SWA layers */
	std::vector<uint32_t> layer_sliding_windows; /* Per-layer window (0 = full, > 0 = SWA) */

	bool     has_qkv_bias         = false;
	bool     has_qk_norm          = false;
	bool     has_attn_output_gate = false; /* qwen35/35moe/4exp full-attn gated Q projection */
	bool     tied_embeddings      = false;
	/* Gemma 1 / 2 / 3 (and reusable) orthogonal model capabilities */
	float embed_scale = 1.0f; /* > 0: post-embed_tokens multiplier (sqrt(d_model) for Gemma) */
	bool has_post_norms = false; /* true: 4-norm block (attn_post_norm + ffn_post_norm) */
	FfnActivation ffn_act = FfnActivation::SwiGlu;
	float attn_scale_override =
		0.0f; /* > 0: replaces 1/sqrt(head_dim), e.g. 1/sqrt(query_pre_attn_scalar) */
	float attn_logit_softcap = 0.0f;  /* > 0: cap * tanh(score / cap) pre-mask */
	float final_logit_softcap = 0.0f; /* > 0: cap * tanh(logit / cap) post-lm_head */

	/* Qwen3.5 / Qwen3.6 / Qwen3.8 hybrid Gated DeltaNet fields */
	uint32_t full_attention_interval = 1;
	std::vector<LayerKind> layer_kinds;

	uint32_t ssm_conv_kernel  = 4;
	uint32_t ssm_key_heads    = 0; /* group_count */
	uint32_t ssm_val_heads    = 0; /* time_step_rank */
	uint32_t ssm_key_dim      = 0; /* state_size */
	uint32_t ssm_val_dim      = 0; /* inner_size / val_heads */
	uint32_t ssm_qkv_dim      = 0; /* 2 * key_heads * key_dim + val_heads * val_dim */
	uint32_t ssm_inner_dim    = 0; /* val_heads * val_dim */
	bool     ssm_gate_sigmoid = false; /* true for qwen4exp (sigmoid(z)), false for qwen35 (silu(z)) */
	bool     ssm_v_head_interleaved = false; /* false: GGUF tiled (vh % k_heads); true: HF safetensors (vh / (v_heads / k_heads)) */

	/* MoE fields (qwen35moe / qwen4exp) */
	uint32_t n_experts            = 0;
	uint32_t n_experts_used       = 0;
	uint32_t d_ff_expert          = 0;
	uint32_t d_ff_shared          = 0;
	bool     has_shared_expert    = false;
	bool     expert_weights_norm  = true;
	float    expert_weights_scale = 1.0f;

	/* Hyper-Connections (qwen4exp low-rank mHC, glm5_next generalized mHC) */
	uint32_t   hc_mult     = 1; /* 1 for standard residual, 4 for qwen4exp / glm5_next */
	uint32_t   hc_low_rank = 0;
	MhcVariant mhc_variant = MhcVariant::Qwen4Exp; /* only meaningful when hc_mult > 1 */

	/* Sparse Indexer Attention (qwen4exp QSA) */
	uint32_t indexer_n_heads = 0;
	uint32_t indexer_head_dim = 0;
	uint32_t indexer_top_k   = 0;
	uint32_t indexer_kpool   = 0; /* common compress_ratio across QSA layers */
	std::vector<uint32_t> compress_ratios; /* per-layer compress ratio (0 = dense attn) */

	/* Per-Layer N-Gram Hash Embeddings (qwen4exp PLE) */
	uint32_t ple_ngram_size       = 0;
	uint32_t ple_heads_per_ngram  = 0;
	uint32_t ple_n_heads          = 0;
	uint32_t ple_head_dim         = 0;
	uint32_t ple_conv_kernel      = 0;
	int32_t  ple_eos_token_id     = -1;
	int32_t  ple_image_token_id   = -1;
	std::vector<uint32_t> ple_layers;
	std::vector<uint64_t> ple_layer_multipliers;
	std::vector<uint32_t> ple_head_offsets;
	std::vector<uint32_t> ple_head_vocab_sizes;

	/* Inkling 2 looped transformer (arch == ArchKind::Inkling2Loop) */
	Inkling2Params inkling2;

	/* DeepSeek-family MLA attention (arch == ArchKind::DeepSeekMla) */
	MlaParams mla;

	/* GLM-5.3-Flash KDA / DSA / generalized-mHC parameters (arch == ArchKind::Glm5Next); mla above holds its MLA geometry */
	Glm5Params glm5;
	/* Dedicated embedding / bidirectional encoder / cross-encoder parameters */
	EncoderParams encoder;
	/* Dedicated Whisper speech-to-text parameters (arch == ArchKind::Whisper) */
	WhisperConfig whisper;
	/* Dedicated Parakeet FastConformer-TDT parameters (arch == ArchKind::Parakeet) */
	ParakeetConfig parakeet;
	/* Dedicated Qwen3-TTS text-to-speech parameters (arch == ArchKind::Qwen3Tts) */
	Qwen3TtsConfig tts;
	/* Dedicated Kokoro-82M text-to-speech parameters (arch == ArchKind::Kokoro) */
	KokoroConfig kokoro;
	/* Dedicated Orpheus-3B text-to-speech parameters (arch == ArchKind::OrpheusTts) */
	OrpheusTtsConfig orpheus;
	/* Multimodal audio-in-VLM encoder parameters (Gemma 4 AudioConformer / Qwen2.5-Omni) */
	AudioVlmConfig audio_vlm;

	/*
	 * DeepSeek-family MoE routing (noaux_tc / group_limited_greedy) and expert
	 * activation. n_experts / n_experts_used / d_ff_expert / d_ff_shared /
	 * has_shared_expert above describe the experts; routed_scaling_factor and
	 * norm_topk_prob mirror expert_weights_scale / expert_weights_norm.
	 */
	uint32_t first_k_dense_replace = 0u;    /* leading trunk layers that use the dense FFN */
	uint32_t n_group               = 1u;    /* expert groups (1: ungrouped top-k) */
	uint32_t topk_group            = 1u;    /* groups kept per token */
	float    routed_scaling_factor = 1.0f;
	bool     norm_topk_prob        = false;
	bool     moe_router_sigmoid    = false; /* sigmoid gating (noaux_tc); false: softmax gating */
	bool     has_router_bias       = false; /* e_score_correction_bias: biases expert selection only */
	float swiglu_limit = 0.0f; /* > 0: clamp limit L on SwiGLU / GptOssSwiGlu experts */

	/* OpenAI gpt-oss (and reusable) attention sinks & MoE routing/activation knobs */
	bool has_attn_sinks = false;         /* per-head scalar sink logits attn_sinks [n_heads] */
	bool moe_softmax_after_topk = false; /* pick top-K logits first, then softmax over K */
	bool moe_router_bias_pre_gate = false; /* add ffn_gate_inp.bias before top-K and softmax */
	bool moe_gate_up_interleaved = false;  /* fused gate_up_exps layout: even=gate, odd=up */
	float swiglu_alpha = 1.0f;             /* sigmoid gain (1.702 for gpt-oss) */
	float swiglu_up_bias = 0.0f;           /* additive offset on clamped up (1.0 for gpt-oss) */

	/* Meta Llama 4 (and reusable Mistral 3) iRoPE, chunked attn, temp tuning, interleaved MoE */
	std::vector<uint8_t> layer_use_rope; /* empty = all RoPE; 0 = NoPE, 1 = RoPE */
	std::vector<uint8_t> layer_is_moe;   /* empty = is_moe() && l >= first_k_dense_replace */
	bool swa_is_chunked = false;         /* chunked local attn: min_pos = (q / W) * W */
	bool qk_norm_weightless =
		false; /* parameterless per-head RMSNorm post-RoPE on RoPE layers */
	float attn_temp_scale =
		0.0f; /* > 0: 1 + s * log1p(floor((pos + offset) / attn_temp_floor_scale)) */
	float attn_temp_floor_scale = 8192.0f;
	float attn_temp_pos_offset =
		1.0f; /* 1.0: Llama 4 floor((pos+1)/floor); 0.0: Mistral 3 floor(pos/floor) */
	bool attn_temp_nope_only =
		true; /* true: Llama 4 NoPE layers; false: all layers (Mistral 3) */
	bool moe_scale_input =
		false; /* Llama 4: scale routed expert (gate, up) by sigmoid score before SwiGLU */

	/* Google Gemma 4 heterogeneous per-layer geometry, KV sharing, parallel MoE, and token PLE */
	std::vector<uint32_t> layer_head_dims;  /* empty = uniform head_dim */
	std::vector<uint32_t> layer_n_kv_heads; /* empty = uniform n_kv_heads */
	std::vector<uint32_t> layer_d_ff; /* empty = uniform d_ff (e.g. use_double_wide_mlp) */
	std::vector<int32_t>
		layer_kv_source;            /* empty or -1 = own KV; >= 0 = producer global layer */
	bool has_v_norm_weightless = false; /* parameterless per-head RMSNorm on Value heads */
	bool attention_k_eq_v = false;      /* global !is_swa layers reuse pre-norm K as V */
	bool has_layer_scalar = false;     /* multiply layer output by blk.{i}.layer_output_scale */
	bool moe_parallel_dense = false;   /* parallel dense MLP + MoE (Gemma 4 26B-A4B) */
	bool moe_router_rms_scale = false; /* unit RMSNorm(r) * (1/sqrt(d)) * router_scale */
	FfnActivation moe_ffn_act =
		FfnActivation::SwiGlu; /* routed expert activation (GeGluTanh for Gemma 4) */
	uint32_t gemma4_ple_dim = 0u;  /* > 0: stateless per-layer token embeddings (E2B/E4B) */
	uint32_t gemma4_ple_vocab_size = 0u; /* rows of per_layer_token_embd (0 -> vocab_size) */

	/* MiniMax-M2 & Cohere Command-R / Command-A orthogonal capabilities */
	bool qk_norm_full_dim =
		false; /* RMSNorm across full q_dim / kv_dim pre-reshape (MiniMax-M2) */
	bool use_layer_norm =
		false; /* Decoder attn_norm & output_norm use no-bias LayerNorm (Cohere) */
	bool qk_norm_per_head_layernorm =
		false; /* Per-head no-bias LayerNorm with 2D [n_heads, head_dim] weight (Command-R+) */
	bool parallel_attn_ffn =
		false; /* Shared attn_norm feeds Attn and FFN in parallel; no ffn_norm (Cohere) */
	float logit_scale =
		0.0f; /* > 0 && != 1: post-lm_head multiplicative logit scale (Cohere, Granite) */

	/* Mamba-2 & Short-Conv hybrid orthogonal capabilities (Nemotron-H, LFM2, Granite 4, Bamba) */
	bool single_sublayer_blocks =
		false; /* Each layer runs only its LayerKind sublayer (Nemotron-H) */
	uint32_t ssm_norm_groups =
		0u; /* Mamba-2 gated RMSNorm groups (0 -> 1; Nemotron-H sets n_groups) */
	float ssm_norm_eps = 0.0f;       /* Mamba-2 gated RMSNorm eps (0 -> rms_norm_eps) */
	float ssm_dt_min = 0.0f;         /* Mamba-2 lower dt clamp (0 = none) */
	float ssm_dt_max = 0.0f;         /* Mamba-2 upper dt clamp (<= 0 = +inf / none) */
	uint32_t shortconv_l_cache = 0u; /* LFM2 ShortConv kernel length (typically 3) */
	uint32_t moe_latent_size =
		0u; /* > 0: Nemotron-H MoE latent bottleneck fc1_latent_proj / fc2_latent_proj */
	float residual_scale =
		1.0f; /* != 1: Granite 4.0 Hybrid residual multiplier (h += scale * sub_out) */

	/* Google Gemma 3n AltUp, Laurel, and Gaussian Top-K activation sparsity */
	static constexpr uint32_t kMaxAltUpInputs = 16u;
	uint32_t altup_num_inputs = 0u;  /* >= 2: AltUp residual stream count (4 for E2B/E4B) */
	uint32_t altup_active_idx = 0u;  /* active stream index (< altup_num_inputs, typically 0) */
	bool altup_correct_scale = true; /* apply blk.{l}.altup_correct_scale before PLE gate */
	uint32_t laurel_rank = 0u; /* > 0: Laurel low-rank residual bottleneck (64 for E2B/E4B) */
	/* Per-layer Gaussian Top-K std multiplier Phi^{-1}(s); finite => active, -inf/empty => dense. */
	std::vector<float> layer_activation_sparsity_std_mul;

	bool has_altup() const
	{
		return altup_num_inputs > 1u;
	}
	bool has_laurel() const
	{
		return laurel_rank > 0u;
	}
	bool is_gemma3n() const
	{
		return arch == ArchKind::Gemma3n;
	}
	bool layer_has_activation_sparsity(uint32_t l) const
	{
		return l < layer_activation_sparsity_std_mul.size() &&
		       std::isfinite(layer_activation_sparsity_std_mul[l]);
	}
	float layer_activation_sparsity_mul(uint32_t l) const
	{
		return (l < layer_activation_sparsity_std_mul.size())
		               ? layer_activation_sparsity_std_mul[l]
		               : -std::numeric_limits<float>::infinity();
	}

	bool uses_noaux_tc_router() const
	{
		return uses_mla() || (moe_router_sigmoid && !moe_router_bias_pre_gate &&
		                      (has_router_bias || n_group > 1u));
	}
	bool has_logit_scale() const
	{
		return logit_scale > 0.0f && logit_scale != 1.0f;
	}
	bool has_residual_scale() const
	{
		return residual_scale != 1.0f;
	}
	uint32_t effective_ssm_norm_groups() const
	{
		return (ssm_norm_groups > 0u) ? ssm_norm_groups : 1u;
	}
	float effective_ssm_norm_eps() const
	{
		return (ssm_norm_eps > 0.0f) ? ssm_norm_eps : rms_eps;
	}
	bool is_nemotron_h() const
	{
		return arch == ArchKind::NemotronH;
	}
	bool is_lfm2() const
	{
		return arch == ArchKind::Lfm2;
	}
	bool is_granite_hybrid() const
	{
		return arch == ArchKind::GraniteHybrid;
	}
	bool is_bamba() const
	{
		return arch == ArchKind::Bamba;
	}
	bool has_any_mamba2() const
	{
		for (uint32_t l = 0u; l < n_layers; l++) {
			if (layer_kind(l) == LayerKind::Mamba2)
				return true;
		}
		return false;
	}
	bool has_any_shortconv() const
	{
		for (uint32_t l = 0u; l < n_layers; l++) {
			if (layer_kind(l) == LayerKind::ShortConv)
				return true;
		}
		return false;
	}

	bool is_moe() const { return n_experts > 0u; }
	uint32_t head_dim_for_layer(uint32_t l) const
	{
		if (l < layer_head_dims.size() && layer_head_dims[l] > 0u)
			return layer_head_dims[l];
		return head_dim;
	}
	uint32_t n_kv_heads_for_layer(uint32_t l) const
	{
		if (l < layer_n_kv_heads.size() && layer_n_kv_heads[l] > 0u)
			return layer_n_kv_heads[l];
		return n_kv_heads;
	}
	uint32_t d_ff_for_layer(uint32_t l) const
	{
		if (l < layer_d_ff.size() && layer_d_ff[l] > 0u)
			return layer_d_ff[l];
		return d_ff;
	}
	int32_t kv_source_layer(uint32_t l) const
	{
		if (l < layer_kv_source.size() && layer_kv_source[l] >= 0)
			return layer_kv_source[l];
		return -1;
	}
	bool layer_owns_kv(uint32_t l) const
	{
		return kv_source_layer(l) < 0;
	}
	bool has_kv_sharing() const
	{
		for (uint32_t l = 0u; l < n_layers; l++) {
			if (!layer_owns_kv(l))
				return true;
		}
		return false;
	}
	/* Lowest global layer index that produces KV reused by a later shared layer (n_layers if none). */
	uint32_t first_kv_producer_layer() const
	{
		uint32_t first = n_layers;
		for (uint32_t l = 0u; l < n_layers; l++) {
			const int32_t src = kv_source_layer(l);
			if (src >= 0 && static_cast<uint32_t>(src) < first)
				first = static_cast<uint32_t>(src);
		}
		return first;
	}
	bool is_swa_layer(uint32_t l) const
	{
		return layer_sliding_window(l) > 0u;
	}
	bool layer_k_eq_v(uint32_t l) const
	{
		return attention_k_eq_v && layer_owns_kv(l) && !is_swa_layer(l);
	}
	uint32_t max_head_dim() const
	{
		uint32_t m = head_dim;
		for (uint32_t d : layer_head_dims) {
			if (d > m)
				m = d;
		}
		return m;
	}
	uint32_t max_n_kv_heads() const
	{
		uint32_t m = n_kv_heads;
		for (uint32_t h : layer_n_kv_heads) {
			if (h > m)
				m = h;
		}
		return m;
	}
	uint32_t max_d_ff() const
	{
		uint32_t m = d_ff;
		for (uint32_t f : layer_d_ff) {
			if (f > m)
				m = f;
		}
		return m;
	}
	bool has_gemma4_ple() const
	{
		return gemma4_ple_dim > 0u;
	}
	bool needs_ple_tokens() const
	{
		return has_ple() || has_gemma4_ple();
	}
	bool layer_uses_rope(uint32_t l) const
	{
		return layer_use_rope.empty() ||
		       (l < layer_use_rope.size() && layer_use_rope[l] != 0u);
	}
	bool is_moe_layer(uint32_t l) const
	{
		if (!is_moe() || l >= n_layers)
			return false;
		if (!layer_is_moe.empty())
			return l < layer_is_moe.size() && layer_is_moe[l] != 0u;
		return l >= first_k_dense_replace;
	}
	bool has_any_dense_ffn_layer() const
	{
		if (!is_moe() || moe_parallel_dense)
			return true;
		for (uint32_t l = 0u; l < n_layers; l++) {
			if (!is_moe_layer(l))
				return true;
		}
		return false;
	}
	uint32_t moe_layer_count(uint32_t limit_layers = 0xFFFFFFFFu) const
	{
		if (!is_moe() || n_experts_used == 0u)
			return 0u;
		const uint32_t end = std::min(n_layers, limit_layers);
		if (is_inkling2())
			return end;
		uint32_t cnt = 0u;
		for (uint32_t l = 0u; l < end; l++) {
			if (is_moe_layer(l))
				cnt++;
		}
		return cnt;
	}
	uint32_t moe_layer_index(uint32_t l) const
	{
		if (!is_moe() || n_experts_used == 0u)
			return 0xFFFFFFFFu;
		if (is_inkling2())
			return (l < n_layers) ? l : 0xFFFFFFFFu;
		if (!is_moe_layer(l))
			return 0xFFFFFFFFu;
		uint32_t idx = 0u;
		for (uint32_t i = 0u; i < l; i++) {
			if (is_moe_layer(i))
				idx++;
		}
		return idx;
	}
	bool layer_uses_attn_temp(uint32_t l) const
	{
		return attn_temp_scale > 0.0f && (!attn_temp_nope_only || !layer_uses_rope(l));
	}
	bool layer_uses_weightless_qk_norm(uint32_t l) const
	{
		return qk_norm_weightless && layer_uses_rope(l);
	}
	bool has_mhc() const { return hc_mult > 1u; }
	bool has_ple() const { return ple_n_heads > 0u && !ple_layers.empty(); }
	bool has_mtp() const { return n_mtp_layers > 0u; }
	bool has_mrope() const { return mrope.enabled; }
	bool is_inkling2() const { return arch == ArchKind::Inkling2Loop; }
	bool is_deepseek_mla() const { return arch == ArchKind::DeepSeekMla; }
	bool is_glm5() const { return arch == ArchKind::Glm5Next; }
	bool is_bert() const
	{
		return arch == ArchKind::Bert;
	}
	bool is_modernbert() const
	{
		return arch == ArchKind::ModernBert;
	}
	bool is_gemma3() const
	{
		return arch == ArchKind::Gemma3;
	}
	bool is_whisper() const
	{
		return arch == ArchKind::Whisper;
	}
	bool is_kokoro() const
	{
		return arch == ArchKind::Kokoro;
	}
	bool is_orpheus_tts() const
	{
		return arch == ArchKind::OrpheusTts;
	}
	bool is_parakeet() const
	{
		return arch == ArchKind::Parakeet;
	}
	bool is_stt() const
	{
		return arch == ArchKind::Whisper || arch == ArchKind::Parakeet;
	}
	bool is_tts() const
	{
		return arch == ArchKind::Qwen3Tts || arch == ArchKind::Kokoro ||
		       arch == ArchKind::OrpheusTts;
	}
	bool has_audio_vlm() const
	{
		return audio_vlm.enabled();
	}
	bool is_bidirectional() const
	{
		return encoder.bidirectional;
	}
	bool is_encoder_only() const
	{
		return encoder.task == ModelTask::Embedding ||
		       encoder.task == ModelTask::CrossEncoderRerank;
	}
	/* Compressed latent-row (MLA) attention with DeepSeek-style noaux_tc MoE: DeepSeekMla and Glm5Next. */
	bool uses_mla() const { return is_deepseek_mla() || is_glm5(); }
	uint32_t mtp_layer_idx() const { return n_layers; }
	uint32_t residual_streams() const
	{
		return has_altup() ? altup_num_inputs : hc_mult;
	}
	uint32_t residual_dim() const
	{
		return d_model * residual_streams();
	}
	/* Hidden row width handed from the trunk to the MTP block (GLM-5.3 hands head-normed d_model, not its hc streams). */
	uint32_t mtp_hidden_dim() const { return is_glm5() ? d_model : residual_dim(); }

	LayerKind layer_kind(uint32_t l) const
	{
		if (l < layer_kinds.size())
			return layer_kinds[l];
		return LayerKind::FullAttention;
	}

	uint32_t layer_sliding_window(uint32_t l) const
	{
		if (l >= n_layers || uses_mla() || is_inkling2() ||
		    !layer_kind_has_kv(layer_kind(l)))
			return 0u;
		if (l < layer_sliding_windows.size())
			return layer_sliding_windows[l];
		return sliding_window;
	}

	bool has_any_swa() const
	{
		for (uint32_t l = 0u; l < n_layers; l++) {
			if (layer_sliding_window(l) > 0u)
				return true;
		}
		return false;
	}

	bool has_any_full_kv() const
	{
		for (uint32_t l = 0u; l < n_layers; l++) {
			if (layer_kind_has_kv(layer_kind(l)) && layer_sliding_window(l) == 0u)
				return true;
		}
		return false;
	}

	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const
	{
		if (layer >= n_layers || is_bidirectional())
			return 0u;
		size_t bytes = 0u;
		const LayerKind kind = layer_kind(layer);
		if (kind == LayerKind::KdaLinearAttention) {
			bytes += (glm5.kda.conv_state_elems() + glm5.kda.delta_state_elems()) * sizeof(float);
		} else if (kind == LayerKind::DsaMla) {
			/* One latent row per token plus the indexer's per-token [key | pool gate] row (the pooled keys are derived). */
			bytes += static_cast<size_t>(n_tokens) * mla.kv_row_elems() * sizeof(uint16_t);
			bytes += static_cast<size_t>(n_tokens) * 2u * glm5.dsa.head_dim * sizeof(float);
		} else if (kind == LayerKind::FullAttention) {
			if (uses_mla()) {
				/* One latent [c_kv | k_pe] row per token, no V cache. */
				bytes += static_cast<size_t>(n_tokens) * mla.kv_row_elems() * sizeof(uint16_t);
			} else {
				const uint32_t sw = layer_sliding_window(layer);
				const uint32_t eff_toks =
					(sw > 0u && n_tokens > sw) ? sw : n_tokens;
				bytes += 2u * static_cast<size_t>(eff_toks) * n_kv_heads *
				         head_dim * sizeof(uint16_t);
			}
			if (qsa_compress_ratio(layer) > 0u && indexer_head_dim > 0u) {
				bytes += static_cast<size_t>(n_tokens) *
					 indexer_head_dim * sizeof(float);
			}
		} else if (kind == LayerKind::ShortConv) {
			const size_t conv_hist =
				(shortconv_l_cache > 1u)
					? static_cast<size_t>(shortconv_l_cache - 1u)
					: 0u;
			bytes += static_cast<size_t>(d_model) * conv_hist * sizeof(float);
		} else if (layer_kind_is_ffn_only(kind)) {
			/* MlpOnly / MoeOnly single-sublayer blocks hold zero KV or recurrent state. */
		} else {
			/* LinearAttention and Mamba2 share conv_dim=ssm_qkv_dim and S=[ssm_val_heads, ssm_val_dim, ssm_key_dim]. */
			const size_t conv_hist = (ssm_conv_kernel > 1u)
						 ? static_cast<size_t>(ssm_conv_kernel - 1u)
						 : 0u;
			const size_t conv_elems = static_cast<size_t>(ssm_qkv_dim) * conv_hist;
			const size_t s_elems = static_cast<size_t>(ssm_val_heads) *
					       ssm_key_dim * ssm_val_dim;
			bytes += (conv_elems + s_elems) * sizeof(float);
		}
		if (is_ple_layer(layer) && ple_conv_kernel > 1u) {
			const size_t dil = (ple_ngram_size > 0u)
					   ? static_cast<size_t>(ple_ngram_size)
					   : 1u;
			const size_t ple_elems = static_cast<size_t>(residual_dim()) *
						 static_cast<size_t>(ple_conv_kernel - 1u) * dil;
			bytes += ple_elems * sizeof(float);
		}
		return bytes;
	}

	bool is_ple_layer(uint32_t l) const
	{
		for (uint32_t pl : ple_layers) {
			if (pl == l)
				return true;
		}
		return false;
	}

	uint32_t qsa_compress_ratio(uint32_t l) const
	{
		if (l < compress_ratios.size())
			return compress_ratios[l];
		return 0u;
	}

	float effective_attn_scale() const
	{
		if (attn_scale_override > 0.0f)
			return attn_scale_override;
		return (head_dim > 0u) ? (1.0f / std::sqrt(static_cast<float>(head_dim))) : 1.0f;
	}

	/*
	 * Append all forward-pass-relevant configuration fields to `buf` for content-addressed
	 * store fingerprinting and prefix-cache namespace isolation. Self-contained and zero-GPU.
	 */
	void append_forward_identity(std::vector<uint8_t> &buf) const
	{
		auto append_pod = [&](const void *ptr, size_t nbytes) {
			const auto *p = static_cast<const uint8_t *>(ptr);
			buf.insert(buf.end(), p, p + nbytes);
		};
		auto append_val = [&](const auto &v) { append_pod(&v, sizeof(v)); };
		auto append_str = [&](const std::string &s) {
			const uint32_t len = static_cast<uint32_t>(s.size());
			append_val(len);
			if (!s.empty())
				append_pod(s.data(), s.size());
		};
		auto append_vec = [&](const auto &vec) {
			const uint32_t n = static_cast<uint32_t>(vec.size());
			append_val(n);
			if (!vec.empty())
				append_pod(vec.data(), vec.size() * sizeof(vec[0]));
		};

		append_str("cinder:cfg-id:v3");

		const uint32_t arch_u32 = static_cast<uint32_t>(arch);
		append_val(arch_u32);
		append_val(vocab_size);
		append_val(n_layers);
		append_val(n_mtp_layers);
		append_val(d_model);
		append_val(d_ff);
		append_val(n_heads);
		append_val(n_kv_heads);
		append_val(head_dim);
		append_val(rotary_dim);
		append_val(rms_eps);
		append_val(rope_theta);
		const uint32_t flags =
			(rope_neox ? (1u << 0) : 0u) | (has_qkv_bias ? (1u << 1) : 0u) |
			(has_qk_norm ? (1u << 2) : 0u) | (has_attn_output_gate ? (1u << 3) : 0u) |
			(tied_embeddings ? (1u << 4) : 0u) | (ssm_gate_sigmoid ? (1u << 5) : 0u) |
			(ssm_v_head_interleaved ? (1u << 6) : 0u) |
			(has_shared_expert ? (1u << 7) : 0u) |
			(expert_weights_norm ? (1u << 8) : 0u) |
			(mla.mla_use_nope ? (1u << 9) : 0u) |
			(mla.rope_interleave ? (1u << 10) : 0u) |
			(norm_topk_prob ? (1u << 11) : 0u) |
			(moe_router_sigmoid ? (1u << 12) : 0u) |
			(has_router_bias ? (1u << 13) : 0u) |
			(glm5.dsa.always_select_tail ? (1u << 14) : 0u) |
			(glm5.dsa.compress ? (1u << 15) : 0u) |
			(glm5.dsa.rope_interleave ? (1u << 16) : 0u) |
			(glm5.dsa.share_for_mtp ? (1u << 17) : 0u) |
			(has_attn_sinks ? (1u << 18) : 0u) |
			(moe_softmax_after_topk ? (1u << 19) : 0u) |
			(moe_router_bias_pre_gate ? (1u << 20) : 0u) |
			(moe_gate_up_interleaved ? (1u << 21) : 0u) |
			(swa_is_chunked ? (1u << 22) : 0u) |
			(qk_norm_weightless ? (1u << 23) : 0u) |
			(attn_temp_nope_only ? (1u << 24) : 0u) |
			(moe_scale_input ? (1u << 25) : 0u) |
			(has_v_norm_weightless ? (1u << 26) : 0u) |
			(attention_k_eq_v ? (1u << 27) : 0u) |
			(has_layer_scalar ? (1u << 28) : 0u) |
			(moe_parallel_dense ? (1u << 29) : 0u) |
			(moe_router_rms_scale ? (1u << 30) : 0u);
		append_val(flags);
		const uint32_t flags2 = (qk_norm_full_dim ? (1u << 0) : 0u) |
		                        (use_layer_norm ? (1u << 1) : 0u) |
		                        (qk_norm_per_head_layernorm ? (1u << 2) : 0u) |
		                        (parallel_attn_ffn ? (1u << 3) : 0u) |
		                        (single_sublayer_blocks ? (1u << 4) : 0u);
		append_val(flags2);
		append_val(logit_scale);
		append_val(residual_scale);
		append_val(ssm_norm_groups);
		append_val(ssm_norm_eps);
		append_val(ssm_dt_min);
		append_val(ssm_dt_max);
		append_val(shortconv_l_cache);
		append_val(moe_latent_size);
		const uint8_t dfa = static_cast<uint8_t>(ffn_act);
		append_val(dfa);
		append_val(attn_temp_scale);
		append_val(attn_temp_floor_scale);
		append_val(attn_temp_pos_offset);
		const uint8_t mfa = static_cast<uint8_t>(moe_ffn_act);
		append_val(mfa);
		append_val(gemma4_ple_dim);
		append_val(gemma4_ple_vocab_size);
		append_val(altup_num_inputs);
		append_val(altup_active_idx);
		const uint8_t acs_flag = altup_correct_scale ? 1u : 0u;
		append_val(acs_flag);
		append_val(laurel_rank);
		append_vec(layer_activation_sparsity_std_mul);
		append_val(rope_scaling.partial_rotary_factor);
		append_vec(rope_scaling.rope_freqs_factors);
		append_vec(layer_head_dims);
		append_vec(layer_n_kv_heads);
		append_vec(layer_d_ff);
		append_vec(layer_kv_source);
		append_vec(layer_use_rope);
		append_vec(layer_is_moe);
		append_val(full_attention_interval);
		const uint32_t nlk = static_cast<uint32_t>(layer_kinds.size());
		append_val(nlk);
		for (LayerKind lk : layer_kinds) {
			const uint8_t lkb = static_cast<uint8_t>(lk);
			append_val(lkb);
		}
		/* SSM / DeltaNet */
		append_val(ssm_conv_kernel);
		append_val(ssm_key_heads);
		append_val(ssm_val_heads);
		append_val(ssm_key_dim);
		append_val(ssm_val_dim);
		/* MoE */
		append_val(n_experts);
		append_val(n_experts_used);
		append_val(d_ff_expert);
		append_val(d_ff_shared);
		append_val(expert_weights_scale);
		append_val(first_k_dense_replace);
		append_val(n_group);
		append_val(topk_group);
		append_val(routed_scaling_factor);
		append_val(swiglu_limit);
		append_val(swiglu_alpha);
		append_val(swiglu_up_bias);
		/* mHC / QSA / PLE */
		append_val(hc_mult);
		append_val(hc_low_rank);
		const uint8_t mhc_v = static_cast<uint8_t>(mhc_variant);
		append_val(mhc_v);
		append_val(indexer_n_heads);
		append_val(indexer_head_dim);
		append_val(indexer_top_k);
		append_val(indexer_kpool);
		append_vec(compress_ratios);
		append_val(ple_ngram_size);
		append_val(ple_heads_per_ngram);
		append_val(ple_n_heads);
		append_val(ple_head_dim);
		append_val(ple_conv_kernel);
		append_val(ple_eos_token_id);
		append_val(ple_image_token_id);
		append_vec(ple_layers);
		append_vec(ple_layer_multipliers);
		append_vec(ple_head_offsets);
		append_vec(ple_head_vocab_sizes);
		/* MLA + YaRN */
		append_val(mla.q_lora_rank);
		append_val(mla.kv_lora_rank);
		append_val(mla.qk_nope_head_dim);
		append_val(mla.qk_rope_head_dim);
		append_val(mla.v_head_dim);
		append_val(mla.attn_scale);
		append_val(mla.rope_yarn_factor);
		append_val(mla.rope_yarn_orig_ctx);
		append_val(mla.rope_yarn_beta_fast);
		append_val(mla.rope_yarn_beta_slow);
		append_val(mla.rope_yarn_mscale);
		/* GLM-5 KDA / DSA */
		append_val(glm5.kda.num_heads);
		append_val(glm5.kda.head_dim);
		append_val(glm5.kda.conv_kernel);
		append_val(glm5.kda.gate_lower_bound);
		append_val(glm5.dsa.n_heads);
		append_val(glm5.dsa.head_dim);
		append_val(glm5.dsa.kpool);
		append_val(glm5.dsa.topk);
		append_val(glm5.sinkhorn_iters);
		append_val(glm5.hc_eps);
		/* Inkling 2 */
		append_val(inkling2.vocab_padded);
		append_val(inkling2.loop_start);
		append_val(inkling2.loop_end);
		append_val(inkling2.loop_passes);
		append_val(inkling2.loop_gate_rank);
		append_val(inkling2.attn_res_block);
		append_val(inkling2.sliding_window);
		append_vec(inkling2.swa_layers);
		append_val(inkling2.rel_dim);
		append_val(inkling2.rel_extent);
		append_val(inkling2.shortconv_kernel);
		append_val(inkling2.log_scale_floor);
		append_val(inkling2.log_scale_alpha);
		append_val(inkling2.qk_clip);
		append_val(inkling2.rel_clip);
		append_val(inkling2.situ_beta);
		append_val(inkling2.situ_linear_beta);
		append_val(inkling2.final_logit_softcap);
		/* Generalized SWA + RoPE scaling */
		append_val(sliding_window);
		append_vec(layer_sliding_windows);
		append_val(rope_theta_local);
		const uint8_t rst = static_cast<uint8_t>(rope_scaling.type);
		append_val(rst);
		append_val(rope_scaling.factor);
		append_val(rope_scaling.orig_ctx);
		append_val(rope_scaling.low_freq_factor);
		append_val(rope_scaling.high_freq_factor);
		append_val(rope_scaling.beta_fast);
		append_val(rope_scaling.beta_slow);
		append_val(rope_scaling.mscale);
		append_val(rope_scaling.mscale_all_dim);
		append_val(rope_scaling.attention_factor);
		if (rope_scaling.type == RopeScalingType::LongRope) {
			append_val(rope_scaling.longrope_max_pos);
			append_vec(rope_scaling.short_factors);
			append_vec(rope_scaling.long_factors);
		}
		/* Gemma / reusable forward-pass capabilities */
		append_val(embed_scale);
		const uint8_t hpn = has_post_norms ? 1u : 0u;
		append_val(hpn);
		append_val(attn_scale_override);
		append_val(attn_logit_softcap);
		append_val(final_logit_softcap);
		/* M-RoPE & vision token IDs */
		const uint8_t mrope_en = mrope.enabled ? 1u : 0u;
		const uint8_t mrope_il = mrope.interleaved ? 1u : 0u;
		append_val(mrope_en);
		append_val(mrope_il);
		append_val(mrope.section[0]);
		append_val(mrope.section[1]);
		append_val(mrope.section[2]);
		append_val(image_token_id);
		append_val(vision_start_token_id);
		append_val(vision_end_token_id);
		/* Audio-in-VLM frontend, encoder geometry, and framing token IDs */
		const uint32_t avlm_arch = static_cast<uint32_t>(audio_vlm.arch);
		append_val(avlm_arch);
		append_val(audio_vlm.sample_rate);
		append_val(audio_vlm.n_mels);
		append_val(audio_vlm.n_fft);
		append_val(audio_vlm.win_length);
		append_val(audio_vlm.hop_length);
		append_val(audio_vlm.f_min_hz);
		append_val(audio_vlm.f_max_hz);
		append_val(audio_vlm.max_soft_tokens);
		append_val(audio_vlm.hidden_size);
		append_val(audio_vlm.intermediate_size);
		append_val(audio_vlm.num_hidden_layers);
		append_val(audio_vlm.num_attention_heads);
		append_val(audio_vlm.head_dim);
		append_val(audio_vlm.conv_kernel_size);
		append_val(audio_vlm.output_proj_dims);
		append_val(audio_vlm.out_hidden_size);
		append_val(audio_vlm.subsampling_conv_channels[0]);
		append_val(audio_vlm.subsampling_conv_channels[1]);
		append_val(audio_vlm.attention_chunk_size);
		append_val(audio_vlm.attention_context_left);
		append_val(audio_vlm.attention_context_right);
		append_val(audio_vlm.attention_logit_cap);
		append_val(audio_vlm.residual_weight);
		append_val(audio_vlm.rms_norm_eps);
		const uint8_t avlm_clipped = audio_vlm.use_clipped_linears ? 1u : 0u;
		append_val(avlm_clipped);
		append_val(audio_vlm.audio_token_id);
		append_val(audio_vlm.boa_token_id);
		append_val(audio_vlm.eoa_token_id);
	}
};

/*
 * Exact OpenAI gpt-oss SwiGLU activation:
 *   g' = (limit > 0) ? min(g, limit) : g       (upper clamp only)
 *   u' = (limit > 0) ? clamp(u, -limit, limit) : u
 *   y  = (g' / (1 + exp(-alpha * g'))) * (u' + up_bias)
 */
inline float gpt_oss_swiglu_f32(float g, float u, float limit, float alpha, float up_bias)
{
	if (limit > 0.0f) {
		if (g > limit)
			g = limit;
		if (u > limit)
			u = limit;
		else if (u < -limit)
			u = -limit;
	}
	const float sig = 1.0f / (1.0f + std::exp(-alpha * g));
	return (g * sig) * (u + up_bias);
}

/*
 * Position-dependent query temperature scaling (Llama 4 NoPE layers & Mistral 3):
 *   tau(pos) = 1.0 + attn_temp_scale * log1p(floor((pos + pos_offset) / attn_temp_floor_scale))
 *   Llama 4 uses pos_offset = 1.0f; Mistral 3 / Ministral 3 uses pos_offset = 0.0f.
 */
inline float attn_temp_multiplier_f32(uint32_t pos, float attn_temp_scale,
                                      float attn_temp_floor_scale,
                                      float attn_temp_pos_offset = 1.0f)
{
	if (attn_temp_scale <= 0.0f || attn_temp_floor_scale <= 0.0f)
		return 1.0f;
	const float bucket = std::floor((static_cast<float>(pos) + attn_temp_pos_offset) /
	                                attn_temp_floor_scale);
	return 1.0f + attn_temp_scale * std::log1p(bucket);
}

/*
 * Lower inclusive key position bound for sliding-window vs. chunked local attention:
 *   is_chunked == false: (q_pos >= W) ? (q_pos + 1 - W) : 0
 *   is_chunked == true:  (q_pos / W) * W
 */
inline uint32_t swa_min_key_pos(uint32_t q_pos, uint32_t window, bool is_chunked)
{
	if (window == 0u)
		return 0u;
	if (is_chunked)
		return (q_pos / window) * window;
	return (q_pos >= window) ? (q_pos + 1u - window) : 0u;
}

/*
 * Standard normal inverse CDF (quantile) Phi^{-1}(p) via Acklam's rational approximation.
 * Accurate to < 1e-6 across (0, 1); returns -inf for p <= 0 and +inf for p >= 1.
 */
inline float normal_icdf_f32(float pf)
{
	if (std::isnan(pf))
		return pf;
	if (pf <= 0.0f)
		return -std::numeric_limits<float>::infinity();
	if (pf >= 1.0f)
		return std::numeric_limits<float>::infinity();

	const double p = static_cast<double>(pf);
	constexpr double a1 = -3.969683028665376e+01;
	constexpr double a2 = 2.209460984245205e+02;
	constexpr double a3 = -2.759285104469687e+02;
	constexpr double a4 = 1.383577518672690e+02;
	constexpr double a5 = -3.066479806614716e+01;
	constexpr double a6 = 2.506628277459239e+00;

	constexpr double b1 = -5.447609879822406e+01;
	constexpr double b2 = 1.615858368580409e+02;
	constexpr double b3 = -1.556989798598866e+02;
	constexpr double b4 = 6.680131188771972e+01;
	constexpr double b5 = -1.328068155288572e+01;

	constexpr double c1 = -7.784894002430293e-03;
	constexpr double c2 = -3.223964580411365e-01;
	constexpr double c3 = -2.400758277161838e+00;
	constexpr double c4 = -2.549732539343734e+00;
	constexpr double c5 = 4.374664141464968e+00;
	constexpr double c6 = 2.938163982698783e+00;

	constexpr double d1 = 7.784695709041462e-03;
	constexpr double d2 = 3.224671290700398e-01;
	constexpr double d3 = 2.445134137142996e+00;
	constexpr double d4 = 3.754408661907416e+00;

	constexpr double p_low = 0.02425;
	constexpr double p_high = 1.0 - p_low;

	double x = 0.0;
	if (p < p_low) {
		const double q = std::sqrt(-2.0 * std::log(p));
		x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
		    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
	} else if (p <= p_high) {
		const double q = p - 0.5;
		const double r = q * q;
		x = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
		    (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
	} else {
		const double q = std::sqrt(-2.0 * std::log(1.0 - p));
		x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
		    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
	}
	return static_cast<float>(x);
}

/*
 * Apply --tts-arch override and populate Orpheus model_dir / snac_model_path metadata.
 * Returns 0 on success or -EINVAL on incompatible override.
 */
inline int tts_apply_arch_override(TtsArchOverride ov, ModelConfig &cfg,
                                   const std::string &model_path,
                                   const std::string &snac_model_path, std::string *err)
{
	if (ov == TtsArchOverride::Qwen3 && cfg.arch != ArchKind::Qwen3Tts) {
		if (err)
			*err = "--tts-arch qwen3 does not match loaded model architecture '" +
			       cfg.arch_name + "'";
		return -EINVAL;
	}
	if (ov == TtsArchOverride::Kokoro && cfg.arch != ArchKind::Kokoro) {
		if (err)
			*err = "--tts-arch kokoro does not match loaded model architecture '" +
			       cfg.arch_name + "'";
		return -EINVAL;
	}
	if (ov == TtsArchOverride::Orpheus) {
		if (cfg.arch == ArchKind::Llama) {
			if (cfg.vocab_size <= static_cast<uint32_t>(kOrpheusFirstAudioMarkerId)) {
				if (err)
					*err = "--tts-arch orpheus requires Orpheus audio token "
					       "vocabulary (> " +
					       std::to_string(kOrpheusFirstAudioMarkerId) +
					       ", got " + std::to_string(cfg.vocab_size) + ")";
				return -EINVAL;
			}
			cfg.arch = ArchKind::OrpheusTts;
			cfg.arch_name = "orpheus_tts";
			cfg.encoder.task = ModelTask::TextToSpeech;
			cfg.orpheus = OrpheusTtsConfig{};
		} else if (cfg.arch != ArchKind::OrpheusTts) {
			if (err)
				*err = "--tts-arch orpheus does not match loaded model "
				       "architecture '" +
				       cfg.arch_name + "'";
			return -EINVAL;
		}
	}
	if (cfg.arch == ArchKind::OrpheusTts) {
		if (!snac_model_path.empty())
			cfg.orpheus.snac_model_path = snac_model_path;
		if (cfg.orpheus.model_dir.empty() && !model_path.empty()) {
			const size_t slash = model_path.find_last_of('/');
			const bool looks_like_gguf =
				model_path.size() >= 5u &&
				model_path.compare(model_path.size() - 5u, 5u, ".gguf") == 0;
			if (looks_like_gguf)
				cfg.orpheus.model_dir = (slash != std::string::npos)
				                                ? model_path.substr(0u, slash)
				                                : std::string(".");
			else
				cfg.orpheus.model_dir = model_path;
		}
	}
	return 0;
}

/* Per-visit Inkling 2 convolution history channels: K, V, attention output, FFN output. */
inline uint32_t inkling2_conv_channels(const ModelConfig &cfg)
{
	return 2u * cfg.n_kv_heads * cfg.head_dim + 2u * cfg.d_model;
}

/* A sliding Inkling 2 layer with a window keeps its K / V in a private ring; every other layer is table-addressed. */
inline bool inkling2_layer_uses_ring(const Inkling2Params &ik, uint32_t layer)
{
	return ik.is_swa(layer) && ik.sliding_window > 0u;
}

/* Visits of physical Inkling 2 layer `layer` per token: loop_passes inside the core, one outside it. */
inline uint32_t inkling2_layer_visits(const Inkling2Params &ik, uint32_t layer)
{
	return (layer >= ik.loop_start && layer < ik.loop_end && ik.loop_passes > 1u)
	               ? ik.loop_passes
	               : 1u;
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_MODEL_CONFIG_H */
