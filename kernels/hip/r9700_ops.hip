/*
 * Cinder Stage 2b.1 / 2b.2: engine/kernels/r9700_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 device kernels
 * matching the exact numerical contract of CpuRefBackend and MetalBackend:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 (hybrid Gated DeltaNet linear + gated full attention)
 *   - Qwen3.5/3.6 MoE (qwen35moe: routed top-K + sigmoid-gated shared expert + MTP)
 *   - Qwen3.8-Flash-Next (qwen4exp: mHC 4-stream + QSA sparse indexer + PLE + Q5_1 MoE + MTP)
 *   - Inkling 2 (inkling2_loop: looped core, depth residuals, relative-bias/sink attention): inkling2_ops.hip
 *   - DeepSeek-family MLA (deepseek2: DeepSeek-V2/V3/R1, GLM-4.7-Flash, Kimi-K2): compressed [c_kv | k_pe] paged
 *       latent KV, absorbed Split-K decode, decompressed asymmetric-head flash prefill and noaux_tc MoE routing:
 *       mla_ops.hip (its matrix multiplications go through the quant registry like every other layer)
 *   - Modular quantization kernels:
 *       * quant_ggml.hip: 12 GGML block types (F32..BF16, IQ4_NL, NVFP4) + Inkling 2 SiTU gate-up
 *       * quant_mlx.hip:  native zero-copy 3-plane MLX Affine Q4/Q8 G32/G64/G128
 *       * quant_fp8.hip:  native zero-copy 2-plane FP8 E4M3FN (Tiled2D/OutputVec/InputVec)
 *       * quant_fp4.hip:  native zero-copy 2-4 plane FP4 E2M1 (NVFP4 block-16 & MXFP4 block-32)
 *       * quant_exl3.hip: native zero-copy 3-plane ExLlamaV3 trellis + Hadamard (3inst/mcg/mul1)
 *       * quant_fitq.hip: native zero-copy 2-4 plane FITQ v1.0 (packed/plain8/int8row/packedrow)
 *       * quant_awq_gptq.hip: native zero-copy 2-4 plane AutoAWQ & AutoGPTQ/GPTQModel
 *   - Zero-replay per-token recurrent state ring (DeltaNet + PLE)
 *   - HIP Graph decode replay: rope_apply_ind, kv_cache_write_paged_ind, gqa_attention_paged_ind and
 *       gqa_attention_paged_splitk_ind (plus the ink2_*_ind kernels of inkling2_ops.hip) read the
 *       decoded token's position / KV rows / slot from a device-resident uint32_t d_step_args[5]
 *       (DecodeStepArgs, engine/hip_graph_cache.h) instead of launch scalars, so one captured launch
 *       sequence stays valid at every position.
 *
 * Compiled offline to HSACO:
 *   macrdna hipcc --genco --offload-arch=gfx1201 -O3 -Iengine/kernels \
 *       engine/kernels/r9700_ops.hip -o build/engine/r9700_ops.hsaco
 *
 * Hardware invariants:
 *   - Wave32 reductions exclusively via __shfl_down / __shfl (width 32); Hadamard butterflies via
 *     wave32_shfl_xor / wave32_fwht_128 (hip_common.hip).
 *   - Zero system-scope PCIe atomics on host-mapped TB5 memory.
 *   - All kernels are extern "C" with plain scalar/pointer arguments for
 *     portable hipModuleGetFunction / hipModuleLaunchKernel ABI.
 */

#include "hip/core/hip_common.hip"
#include "hip/quant/quant_ggml.hip"
#include "hip/quant/quant_ggml_dot.hip"
#include "hip/quant/quant_ggml_dot_super.hip"
#include "hip/quant/quant_ggml_embed.hip"
#include "hip/quant/quant_ggml_gemv.hip"
#include "hip/quant/quant_ggml_gemv_q.hip"
#include "hip/quant/quant_ggml_gemv_super.hip"
#include "hip/quant/quant_ggml_moe.hip"
#include "hip/quant/quant_ggml_wmma_tile.hip"
#include "hip/quant/quant_ggml_wmma.hip"
#include "hip/quant/quant_mlx.hip"
#include "hip/quant/quant_fp8.hip"
#include "hip/quant/quant_fp4.hip"
#include "hip/quant/quant_exl3.hip"
#include "hip/quant/quant_fitq.hip"
#include "hip/quant/quant_fitq_rot.hip"
#include "hip/quant/quant_fitq_dot.hip"
#include "hip/quant/quant_fitq_gemv.hip"
#include "hip/quant/quant_fitq_moe.hip"
#include "hip/quant/quant_fitq_moe_grouped.hip"
#include "hip/quant/quant_awq_gptq.hip"
#include "hip/modalities/inkling2_ops.hip"
#include "hip/models/encoder_ops.hip"
#include "hip/modalities/vision_ops.hip"
#include "hip/modalities/whisper_ops.hip"
#include "hip/modalities/tts_ops.hip"
#include "hip/modalities/tts_extra_ops.hip"
#include "hip/modalities/audio_vlm_ops.hip"
#include "hip/modalities/parakeet_ops.hip"
#include "hip/models/lora_ops.hip"
#include "hip/models/eagle3_ops.hip"
#include "hip/models/mamba2_ops.hip"
#include "hip/models/gemma3n_ops.hip"


/* Fifth DecodeStepArgs word (inkling2_ops.hip documents words 0..3): the RoPE position of the decoded token,
 * max(0, pos + mrope_delta). It differs from DECODE_STEP_ARG_POS (the KV row) only for VLM slots whose decode
 * RoPE is offset by a 3D MRoPE delta; KV writes and attention keep reading DECODE_STEP_ARG_POS / _N_KV. */
static constexpr uint32_t DECODE_STEP_ARG_ROPE_POS = 4u;

/* The paged KV layout (KV_TYPE_*, KV_BLOCK_SIZE / KV_BLOCK_SHIFT, kv_pool_row_offset) and the F16 / Q8_0 / Q4_0 row
 * codecs (kv_pack_group32, kv_load_elem) live in hip_common.hip, shared with inkling2_ops.hip. */


#include "hip/core/hip_norm_rope.hip"
#include "hip/attn/hip_gqa_attn.hip"
#include "hip/attn/hip_gqa_paged.hip"
#include "hip/attn/hip_gqa_paged_attn.hip"
#include "hip/attn/hip_gqa_splitk.hip"
/* Stage 1B: tiled paged FlashAttention prefill; consumes KV_TYPE_*, KV_BLOCK_SIZE, kv_pool_row_offset, kv_load_elem above. */
#include "hip/attn/hip_flash_attn.hip"

/* DeepSeek-family MLA: compressed-KV commit / gather, absorbed Split-K decode, decompressed flash prefill and
 * noaux_tc MoE routing; consumes the paged-KV helpers above and the FlashAttention constants / helpers just included. */
#include "hip/models/mla_ops.hip"

/* GLM-5.3-Flash (ArchKind::Glm5Next): generalized mHC, Kimi Delta Attention, DeepSeek Sparse Attention indexer + sparse
 * absorbed decode, clamped-SwiGLU expert helpers; consumes the MLA constants and latent row addressing just included. */
#include "hip/models/glm5_ops.hip"

/* -------------------------------------------------------------------------- */

#include "hip/core/hip_elementwise.hip"
#include "hip/attn/hip_deltanet.hip"
/* Stage 1B: chunked WY DeltaNet prefill (2-stage on-chip state); self-contained on hip_common.hip. */
#include "hip/attn/hip_deltanet_chunk.hip"


#include "hip/models/moe_ops.hip"
#include "hip/models/moe_group_ops.hip"
#include "hip/models/qwen4_mhc_ops.hip"
#include "hip/models/qwen4_qsa_index_ops.hip"
#include "hip/models/qwen4_qsa_attn_ops.hip"
#include "hip/models/qwen4_ple_ops.hip"
#include "hip/models/scope_ops.hip"
#include "hip/models/head_screen_ops.hip"
#include "hip/models/head_screen_gather_ops.hip"
#include "hip/models/dflash2_ops.hip"
