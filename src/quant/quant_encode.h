/*
 * Cinder: engine/quant_encode.h
 *
 * Shared multi-threaded CPU quantization encoders and canonical projection
 * eligibility helpers used by both load-time ISQ (`IsqModelStore`) and the
 * offline `cinder quantize` CLI:
 *   - MLX Affine (2, 3, 4, 5, 6, 8-bit; group_size 32, 64, 128)
 *   - MLX / OCP MXFP4 (adjacent E2M1 nibbles + U8 E8M0 block-32 scales)
 *   - Hugging Face FP8 E4M3FN (per-row OutputVec & 2D [br, bk] Tiled2D scales)
 *   - GGML block encoders (Q8_0, Q4_0, MXFP4, Q4_K, Q6_K)
 */
#ifndef CINDER_ENGINE_QUANT_ENCODE_H
#define CINDER_ENGINE_QUANT_ENCODE_H

#include "core/model_config.h"

#include <cstdint>
#include <functional>
#include <string_view>

namespace cinder
{

/* Run `fn(begin, end)` across [0, total_items) using up to `threads` workers (0 = auto). */
void quant_parallel_for(uint64_t total_items, uint32_t threads,
                        const std::function<void(uint64_t begin, uint64_t end)> &fn);

/* Returns true iff `canon_name` is a quantizable `blk.<L>.*` or `blk.<L>.nextn.*` projection. */
bool is_quantizable_canonical_projection(std::string_view canon_name);

/*
 * Returns true iff canonical tensor `(canon_name, ndims, K)` is eligible for quantization
 * under `block_size` (with opt-in `quantize_embed` / `quantize_output`).
 */
bool is_quantizable_canonical_tensor(std::string_view canon_name, uint32_t ndims, uint64_t K,
                                     uint32_t block_size, bool quantize_embed,
                                     bool quantize_output);

/* Decode one unquantized float row (F32 / F16 / BF16) to FP32. */
void quant_decode_float_row(const uint8_t *src, PlaneDtype dt, uint32_t K, float *dst);

/* Encode one FP32 row to F32 / F16 / BF16 (IEEE F16, round-to-nearest-even BF16). */
void quant_encode_float_row(const float *src, uint32_t K, PlaneDtype dt, uint8_t *dst);

/*
 * Generalized MLX Affine row encoder:
 *   bits       in {2, 3, 4, 5, 6, 8}
 *   group_size in {32, 64, 128}
 *   K          positive multiple of group_size
 *
 * Output buffers:
 *   dst_words:      (K / 32) * bits * 4 bytes (little-endian uint32_t packed words)
 *   dst_scales_f16: (K / group_size) * 2 bytes (F16)
 *   dst_biases_f16: (K / group_size) * 2 bytes (F16)
 */
void quant_encode_row_mlx_affine(const float *src, uint32_t K, uint32_t bits, uint32_t group_size,
                                 uint8_t *dst_words, uint8_t *dst_scales_f16,
                                 uint8_t *dst_biases_f16);

/*
 * MLX / OCP MXFP4 row encoder (block-32 E8M0 scales, adjacent E2M1 nibbles):
 *   dst_words: (K / 2) bytes (little-endian uint32_t words when viewed as [K / 8] U32)
 *   dst_e8m0:  (K / 32) bytes (U8 E8M0 exponents)
 */
void quant_encode_row_mxfp4_packed(const float *src, uint32_t K, uint8_t *dst_words,
                                   uint8_t *dst_e8m0);

/* HF FP8 E4M3FN per-row encoder (dst_fp8: K bytes, *dst_scale: F32 weight_scale_inv). */
void quant_encode_row_fp8(const float *src, uint32_t K, uint8_t *dst_fp8, float *dst_scale);

/*
 * HF FP8 E4M3FN 2D block-scaled encoder for one [R, K] matrix slice:
 *   dst_fp8:    R * K bytes (RowMajor F8_E4M3)
 *   dst_scales: ceil(R / br) * ceil(K / bk) F32 weight_scale_inv values
 */
void quant_encode_matrix_fp8_block2d(const float *src_rk, uint32_t R, uint32_t K, uint32_t br,
                                     uint32_t bk, uint32_t threads, uint8_t *dst_fp8,
                                     float *dst_scales);

/*
 * GGML block row encoder (K must be a positive multiple of ggml_block_size(type)).
 * Supported types: Q8_0, Q4_0, MXFP4, Q4_K, Q6_K.
 * Returns 0 on success, -EINVAL on bad arguments/alignment, -ENOTSUP for unsupported GgmlType.
 */
int quant_encode_row_ggml(GgmlType type, const float *src, uint32_t K, uint8_t *dst_blk);

} /* namespace cinder */

#endif /* CINDER_ENGINE_QUANT_ENCODE_H */
