/*
 * Cinder: engine/quant_exl3.h
 *
 * Native ExLlamaV3 (WeightFormat::Exl3) constants, circular tile bitstream
 * decoder, procedural codebooks (3inst / mcg / mul1), orthonormal 128-point
 * Sylvester Hadamard transform, bundle validator, and CPU QuantCpuOps oracle.
 */
#ifndef CINDER_ENGINE_QUANT_EXL3_H
#define CINDER_ENGINE_QUANT_EXL3_H

#include "core/model_config.h"
#include "quant/quant_format.h"

#include <cstdint>

namespace cinder {

enum class Exl3Codebook : uint32_t {
	Inst3 = 0u,
	Mcg   = 1u,
	Mul1  = 2u,
};

inline constexpr uint32_t kExl3CodebookMask = 0x3u;
inline constexpr uint32_t kExl3FlagHalfBit  = 0x4u;
inline constexpr uint32_t kExl3HadamardDim  = 128u;
inline constexpr uint32_t kExl3TileDim      = 16u;

inline constexpr uint32_t kExl3Inst3Mul     = 89226354u;
inline constexpr uint32_t kExl3Inst3Add     = 64248484u;
inline constexpr uint32_t kExl3McgMul       = 0xCBAC1FEDu;
inline constexpr uint32_t kExl3Mul1Mul      = 0x83DCD12Du;
inline constexpr uint32_t kExl3Mask         = 0x8FFF8FFFu;
inline constexpr uint32_t kExl3Flip         = 0x3B603B60u;
inline constexpr uint16_t kExl3Mul1ScaleF16 = 0x1EEEu;
inline constexpr uint16_t kExl3Mul1BiasF16  = 0xC931u;

bool     exl3_halves_valid(uint32_t halves, Exl3Codebook cb);
bool     exl3_codebook_from_flags(uint32_t format_flags, Exl3Codebook &out);
uint32_t exl3_tile_words_u16(uint32_t halves);
uint64_t exl3_trellis_nbytes(uint64_t K, uint64_t N_pad, uint32_t halves);

uint16_t exl3_decode_state(const uint16_t *tile_u16, uint32_t halves, uint32_t p);
uint16_t exl3_codebook_f16_bits(uint16_t s, Exl3Codebook cb);
float    exl3_codebook_f32(uint16_t s, Exl3Codebook cb);
void     exl3_fwht_128(float *v);

int  exl3_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert);
void exl3_dequant_block_128(const WeightBundle &wb,
			    uint64_t blk_n,
			    uint64_t K,
			    float *out_128_by_K);

const QuantCpuOps &exl3_cpu_ops();

} /* namespace cinder */

#endif /* CINDER_ENGINE_QUANT_EXL3_H */
