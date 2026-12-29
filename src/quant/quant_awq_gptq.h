/*
 * Cinder: engine/quant_awq_gptq.h
 *
 * Native zero-copy AutoAWQ (gemm / gemv) and AutoGPTQ / GPTQModel (4-bit & 8-bit,
 * symmetric & asymmetric, gptq & gptq_v2, desc_act false & true) format contract,
 * bundle validator, and CPU QuantCpuOps reference oracle (WeightFormat::AwqGptq).
 *
 * Plane layout (2-4 planes, within kMaxWeightPlanes = 4):
 *   plane 0: qweight (I32)
 *     - AwqGemm: OpaqueBlob [K, R/8]       (4-bit, AWQ order_map interleaved along R)
 *     - AwqGemv: RowMajor   [R, K/8]       (4-bit, sequential nibbles along K)
 *     - Gptq:    OpaqueBlob [K/pack, R]    (4|8-bit, sequential along K; pack = 32/bits)
 *   plane 1: scales (F16 | BF16 | F32)
 *     - AwqGemm: OpaqueBlob [ng, R]        (ng = K / group_size)
 *     - AwqGemv: RowMajor   [R, ng]
 *     - Gptq:    OpaqueBlob [ng, R]
 *   plane 2 (optional, kAwqGptqFlagHasQzeros): qzeros (I32)
 *     - AwqGemm: OpaqueBlob [ng, R/8]      (AWQ order_map interleaved, no +1 offset)
 *     - AwqGemv: RowMajor   [R, ng/8]      (sequential nibbles along ng, no +1 offset)
 *     - Gptq:    OpaqueBlob [ng, R/pack]   (sequential along R; +1 when ZeroPlusOne set)
 *   plane 2 or 3 (optional, kAwqGptqFlagHasGIdx, Gptq only): g_idx (I32)
 *     - InputVec [K] (per-input-channel group index, validated 0 <= g_idx[k] < ng)
 *
 * format_meta[0] carries logical output row count R for non-row-sliceable
 * OpaqueBlob layouts (AwqGemm, Gptq) and must be 0 for RowMajor AwqGemv (so
 * zero-copy RowMajor row slicing stays format-agnostic).
 * format_meta[1] is reserved and must be 0.
 */
#ifndef CINDER_ENGINE_QUANT_AWQ_GPTQ_H
#define CINDER_ENGINE_QUANT_AWQ_GPTQ_H

#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cstdint>

namespace cinder
{

inline constexpr uint32_t kAwqGptqKindMask = 0x3u;
inline constexpr uint32_t kAwqGptqKindAwqGemm = 0u;
inline constexpr uint32_t kAwqGptqKindAwqGemv = 1u;
inline constexpr uint32_t kAwqGptqKindGptq = 2u;

inline constexpr uint32_t kAwqGptqFlagHasQzeros = 1u << 2;
inline constexpr uint32_t kAwqGptqFlagZeroPlusOne = 1u << 3;
inline constexpr uint32_t kAwqGptqFlagHasGIdx = 1u << 4;
inline constexpr uint32_t kAwqGptqKnownFlagsMask =
	kAwqGptqKindMask | kAwqGptqFlagHasQzeros | kAwqGptqFlagZeroPlusOne | kAwqGptqFlagHasGIdx;

/*
 * Inverse bit-shift table for AutoAWQ GEMM order_map = [0, 2, 4, 6, 1, 3, 5, 7].
 * For logical output row r (sub = r & 7), nibble lives at bit offset
 * kAwqGemmReverseShift[sub] inside the packed 32-bit word at column (r >> 3).
 */
inline constexpr uint8_t kAwqGemmReverseShift[8] = {0u, 16u, 4u, 20u, 8u, 24u, 12u, 28u};

inline uint32_t awq_gptq_kind(uint32_t format_flags)
{
	return format_flags & kAwqGptqKindMask;
}

inline bool awq_gptq_has_qzeros(uint32_t format_flags)
{
	return (format_flags & kAwqGptqFlagHasQzeros) != 0u;
}

inline bool awq_gptq_zero_plus_one(uint32_t format_flags)
{
	return (format_flags & kAwqGptqFlagZeroPlusOne) != 0u;
}

inline bool awq_gptq_has_g_idx(uint32_t format_flags)
{
	return (format_flags & kAwqGptqFlagHasGIdx) != 0u;
}

inline uint32_t awq_gptq_expected_n_planes(uint32_t format_flags)
{
	return 2u + (awq_gptq_has_qzeros(format_flags) ? 1u : 0u) +
	       (awq_gptq_has_g_idx(format_flags) ? 1u : 0u);
}

inline uint32_t awq_gptq_g_idx_plane(uint32_t format_flags)
{
	if (!awq_gptq_has_g_idx(format_flags))
		return kMaxWeightPlanes;
	return awq_gptq_has_qzeros(format_flags) ? 3u : 2u;
}

/*
 * Validate an AwqGptq WeightBundle for a 2D matrix (is_expert == false) or 3D
 * stacked expert tensor (is_expert == true). When materialized and has_g_idx is
 * set, validates 0 <= g_idx[k] < K / group_size for every k (and every expert
 * when expert_stride > 0).
 */
int awq_gptq_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert,
                             uint32_t expected_experts = 0u);

const QuantCpuOps &awq_gptq_cpu_ops();

} /* namespace cinder */

#endif /* CINDER_ENGINE_QUANT_AWQ_GPTQ_H */
