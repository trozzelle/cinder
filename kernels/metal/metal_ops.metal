/*
 * Cinder: engine/kernels/metal_ops.metal
 *
 * Apple Silicon Metal 4 MSL compute kernels matching the exact numerical
 * contract of CpuRefBackend across:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 (hybrid Gated DeltaNet linear + gated full attention)
 *   - Qwen3.5/3.6 MoE (qwen35moe: top-K routed experts + gated shared expert + expert-split)
 *   - Qwen3.8-Flash-Next (qwen4exp: mHC + QSA sparse indexer + PLE + GDN sigmoid + MoE + MTP)
 *   - Modular quantization kernel modules:
 *       quant_ggml.metal (1-plane GGML blocks: F32..IQ4_NL, BF16)
 *       quant_mlx.metal  (zero-copy 3-plane MLX Affine: Q4/Q8_G{32,64,128})
 *       quant_fp8.metal  (zero-copy 2-plane FP8 E4M3FN: Tiled2D/OutputVec/InputVec)
 *       quant_exl3.metal (zero-copy 3-plane native EXL3 trellis + Hadamard: decode GEMV, 32x128 MMA, MoE)
 *       quant_fp4.metal  (zero-copy 2-4 plane native FP4 E2M1: NVFP4 block-16 & OCP MXFP4 block-32)
 *       quant_fitq.metal (zero-copy 2-4 plane native FITQ v1.0: t2..t6, plain8, int8row, packedrow)
 *       quant_awq_gptq.metal (zero-copy 2-4 plane native AutoAWQ gemm/gemv & AutoGPTQ/GPTQModel 4/8-bit)
 *   - Inkling 2 (inkling2_loop) architecture kernels: inkling2_ops.metal
 */

#include <metal_stdlib>
using namespace metal;

#include "shared/metal_params.h"
#include "metal/core/metal_common.metal"
#include "metal/core/metal_mma.metal"
#include "metal/quant/quant_ggml.metal"
#include "metal/quant/quant_ggml_dot.metal"
#include "metal/quant/quant_ggml_dot_super.metal"
#include "metal/quant/quant_ggml_embed.metal"
#include "metal/quant/quant_ggml_gemv.metal"
#include "metal/quant/quant_ggml_gemv_k.metal"
#include "metal/quant/quant_ggml_moe.metal"
#include "metal/quant/quant_ggml_mma.metal"
#include "metal/quant/quant_mlx.metal"
#include "metal/quant/quant_fp8.metal"
#include "metal/quant/quant_exl3.metal"
#include "metal/quant/quant_fp4.metal"
#include "metal/quant/quant_fitq.metal"
#include "metal/quant/quant_fitq_rot.metal"
#include "metal/quant/quant_fitq_dot.metal"
#include "metal/quant/quant_fitq_gemv.metal"
#include "metal/quant/quant_fitq_moe.metal"
#include "metal/quant/quant_fitq_moe_grouped.metal"
#include "metal/quant/quant_awq_gptq.metal"
#include "metal/modalities/inkling2_ops.metal"
#include "metal/models/lora_ops.metal"
#include "metal/models/head_screen_ops.metal"
#include "metal/models/dflash2_ops.metal"
#include "metal/models/eagle3_ops.metal"


#include "metal/core/metal_norm_rope.metal"
#include "metal/attn/metal_gqa_attn.metal"
#include "metal/attn/metal_flash_attn.metal"
#include "metal/models/mla_ops.metal"
#include "metal/models/glm5_ops.metal"
#include "metal/models/encoder_ops.metal"
#include "metal/modalities/vision_ops.metal"
#include "metal/modalities/whisper_ops.metal"
#include "metal/modalities/tts_ops.metal"
#include "metal/modalities/tts_extra_ops.metal"
#include "metal/modalities/audio_vlm_ops.metal"
#include "metal/modalities/parakeet_ops.metal"
#include "metal/models/mamba2_ops.metal"


#include "metal/core/metal_elementwise.metal"
#include "metal/models/gemma3n_ops.metal"
#include "metal/attn/metal_deltanet.metal"
#include "metal/attn/metal_deltanet_chunk.metal"
#include "metal/models/moe_ops.metal"
#include "metal/models/qwen4_mhc_ops.metal"
#include "metal/models/qwen4_qsa_ops.metal"
#include "metal/models/qwen4_ple_ops.metal"
#include "metal/models/scope_ops.metal"
