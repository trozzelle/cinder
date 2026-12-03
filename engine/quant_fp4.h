/*
 * Cinder: engine/quant_fp4.h
 *
 * Native FP4 E2M1 (WeightFormat::Fp4) constants, scalar decoders (E2M1 LUT,
 * OCP FP8 E4M3FN, IEEE/OCP E8M0), bundle validator, block dequantizer, and
 * CPU QuantCpuOps reference oracle for ModelOpt/HF NVFP4 (block-16) and
 * OCP MXFP4 (block-32).
 *
 * Plane layout:
 *   plane 0: RowMajor U8 packed E2M1 nibbles [R, K/2] (low nibble = even col,
 *            high nibble = odd col; 3D experts: [E, R, K/2]).
 *   plane 1: Tiled2D(tile_r=1, tile_k=16|32) block scales:
 *            - NVFP4: F8E4M3 [R, K/16] (or [E, R, K/16])
 *            - MXFP4: U8 E8M0 [R, K/32] (or [E, R, K/32])
 *   plane 2 (optional, kFp4FlagHasGlobalScale): F32 weight_scale_2 scalar [1]
 *            or per-expert [E] (InputVec preferred for row-splitting; OpaqueBlob
 *            also accepted for whole-matrix/per-expert descriptors).
 *   plane 3 (optional, kFp4FlagHasInputScale; or plane 2 if no global scale):
 *            F32 input_scale calibration scalar [1] or [E], validated positive
 *            finite on load and NOT multiplied into dequantized FP32 weights.
 */
#ifndef CINDER_ENGINE_QUANT_FP4_H
#define CINDER_ENGINE_QUANT_FP4_H

#include "model_config.h"
#include "quant_format.h"

#include <cstdint>
#include <cstring>

namespace cinder {

inline constexpr uint32_t kFp4FlagMxfp4          = 1u << 0;
inline constexpr uint32_t kFp4FlagHasGlobalScale = 1u << 1;
inline constexpr uint32_t kFp4FlagHasInputScale  = 1u << 2;
inline constexpr uint32_t kFp4KnownFlagsMask =
	kFp4FlagMxfp4 | kFp4FlagHasGlobalScale | kFp4FlagHasInputScale;

inline constexpr uint32_t kFp4Nvfp4GroupSize = 16u;
inline constexpr uint32_t kFp4Mxfp4GroupSize = 32u;

/* Exact 16-entry OCP/NV FP4 E2M1 lookup table (sign bit 3, 2-bit exp bias 1, 1-bit mantissa). */
inline constexpr float kFp4E2M1Lut[16] = {
	 0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
	-0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float fp4_e2m1_decode(uint8_t nibble)
{
	return kFp4E2M1Lut[nibble & 0x0Fu];
}

/*
 * Exact OCP MX E8M0 biased-127 exponent decoder:
 *   e == 0      -> 2^-127 (IEEE-754 FP32 subnormal 0x00400000)
 *   1 <= e <= 254 -> 2^(e - 127) (IEEE-754 FP32 normal e << 23)
 *   e == 0xFF   -> 0.0f NaN guard (rejected explicitly by validate_bundle / loader)
 */
inline float fp4_e8m0_to_f32(uint8_t e)
{
	if (e == 0xFFu)
		return 0.0f;
	const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

/* Exact OCP FP8 E4M3FN -> FP32 scalar decoder (bias 7, max +/-448, 0x7F/0xFF NaN). */
inline float fp4_f8e4m3_to_f32(uint8_t b)
{
	return fp8_e4m3fn_to_f32(b);
}

inline bool fp4_is_mxfp4(uint32_t format_flags)
{
	return (format_flags & kFp4FlagMxfp4) != 0u;
}

inline bool fp4_has_global_scale(uint32_t format_flags)
{
	return (format_flags & kFp4FlagHasGlobalScale) != 0u;
}

inline bool fp4_has_input_scale(uint32_t format_flags)
{
	return (format_flags & kFp4FlagHasInputScale) != 0u;
}

inline uint32_t fp4_expected_group_size(uint32_t format_flags)
{
	return fp4_is_mxfp4(format_flags) ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
}

inline uint32_t fp4_expected_n_planes(uint32_t format_flags)
{
	return 2u + (fp4_has_global_scale(format_flags) ? 1u : 0u) +
	       (fp4_has_input_scale(format_flags) ? 1u : 0u);
}

inline uint32_t fp4_global_scale_plane(uint32_t format_flags)
{
	return fp4_has_global_scale(format_flags) ? 2u : kMaxWeightPlanes;
}

inline uint32_t fp4_input_scale_plane(uint32_t format_flags)
{
	if (!fp4_has_input_scale(format_flags))
		return kMaxWeightPlanes;
	return fp4_has_global_scale(format_flags) ? 3u : 2u;
}

/*
 * Validate an FP4 WeightBundle for a 2D matrix (is_expert == false) or 3D
 * stacked expert tensor (is_expert == true). When expected_experts > 0 and
 * is_expert == true, additionally checks that every plane spans at least
 * expected_experts experts.
 */
int fp4_validate_bundle(const WeightBundle &wb,
			uint32_t K,
			uint32_t R,
			bool is_expert,
			uint32_t expected_experts = 0u);

/* Dequantize a single FP4 sub-block (16 elements NVFP4, 32 elements MXFP4) into FP32. */
void fp4_dequant_block(const WeightBundle &wb,
		       uint64_t row_idx,
		       uint64_t block_idx,
		       uint64_t ne0,
		       float *out);

const QuantCpuOps &fp4_cpu_ops();

} /* namespace cinder */

#endif /* CINDER_ENGINE_QUANT_FP4_H */
