/*
 * Cinder Stage 2b.1 / 2b.2: engine/ggml_dequant.h
 *
 * Shared IEEE-754 FP16/BF16 conversions, alignment-safe GGML block
 * dequantization (F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K,
 * Q5_K, Q6_K, IQ3_XXS, IQ4_NL, IQ3_S, IQ4_XS, NVFP4), and tensor validation
 * helpers shared across CPU, Metal 4, and R9700 HIP backends.
 */
#ifndef CINDER_ENGINE_GGML_DEQUANT_H
#define CINDER_ENGINE_GGML_DEQUANT_H

#include "core/model_config.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cinder {

inline uint16_t read_u16_le(const uint8_t *p)
{
	return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
				     (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t read_u32_le(const uint8_t *p)
{
	return static_cast<uint32_t>(p[0]) |
	       (static_cast<uint32_t>(p[1]) << 8) |
	       (static_cast<uint32_t>(p[2]) << 16) |
	       (static_cast<uint32_t>(p[3]) << 24);
}

inline void write_u16_le(uint8_t *p, uint16_t v)
{
	p[0] = static_cast<uint8_t>(v & 0xFFu);
	p[1] = static_cast<uint8_t>(v >> 8);
}

inline float f16_to_f32(uint16_t h)
{
	uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
	uint32_t exp  = (h >> 10) & 0x1Fu;
	uint32_t mant = h & 0x3FFu;
	uint32_t bits = 0u;

	if (exp == 0u) {
		if (mant == 0u) {
			bits = sign;
		} else {
			int32_t e = 1;
			while ((mant & 0x400u) == 0u) {
				mant <<= 1;
				e--;
			}
			mant &= 0x3FFu;
			bits = sign | (static_cast<uint32_t>(e + 112) << 23) | (mant << 13);
		}
	} else if (exp == 31u) {
		bits = sign | 0x7F800000u | (mant << 13);
	} else {
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}

	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

inline uint16_t f32_to_f16(float f)
{
	uint32_t bits = 0u;
	std::memcpy(&bits, &f, sizeof(bits));

	uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
	uint32_t exp  = (bits >> 23) & 0xFFu;
	uint32_t mant = bits & 0x7FFFFFu;

	if (exp == 0xFFu) {
		if (mant != 0u)
			return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
		return static_cast<uint16_t>(sign | 0x7C00u);
	}

	int32_t e = static_cast<int32_t>(exp) - 112;
	if (e <= 0) {
		if (e < -10)
			return sign;
		uint32_t m = mant | 0x800000u;
		uint32_t shift = static_cast<uint32_t>(14 - e);
		uint32_t round_bit = 1u << (shift - 1u);
		uint32_t sticky = (m & (round_bit - 1u)) != 0u ? 1u : 0u;
		uint32_t half_m = m >> shift;
		if ((m & round_bit) != 0u && (sticky != 0u || (half_m & 1u) != 0u))
			half_m++;
		return static_cast<uint16_t>(sign | half_m);
	}

	if (e >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);

	uint32_t round_bit = 0x1000u;
	uint32_t sticky = (mant & 0x0FFFu) != 0u ? 1u : 0u;
	uint32_t half_m = mant >> 13;
	if ((mant & round_bit) != 0u && (sticky != 0u || (half_m & 1u) != 0u)) {
		half_m++;
		if (half_m == 0x400u) {
			half_m = 0u;
			e++;
			if (e >= 31)
				return static_cast<uint16_t>(sign | 0x7C00u);
		}
	}

	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | half_m);
}

inline float bf16_to_f32(uint16_t b)
{
	uint32_t bits = static_cast<uint32_t>(b) << 16;
	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

inline uint16_t f32_to_bf16(float f)
{
	uint32_t bits = 0u;
	std::memcpy(&bits, &f, sizeof(bits));
	if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
		return static_cast<uint16_t>((bits >> 16) | 0x0040u);
	uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
	return static_cast<uint16_t>((bits + rounding) >> 16);
}

inline constexpr int8_t kvalues_iq4nl[16] = {
	-127, -104, -83, -65, -49, -35, -22, -10,
	   1,   13,  25,  38,  53,  69,  89, 113,
};

/* E2M1 code points doubled so they are exact integers (NVFP4 / MXFP4 LUT). */
inline constexpr int8_t kvalues_nvfp4[16] = {
	0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

/* UE4M3 (unsigned 4-bit exponent, 3-bit mantissa, bias 7) scale to float,
 * halved to compensate for the doubled E2M1 table. 0x00 and 0x7F (NaN) -> 0. */
inline float ue4m3_to_f32(uint8_t x)
{
	if (x == 0u || x == 0x7Fu)
		return 0.0f;
	const int exp = (x >> 3) & 0xF;
	const int man = x & 7;
	const float raw = (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
				     : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
	return raw * 0.5f;
}

/* Upstream ggml E8M0 half-scale (0.5 * 2^(x - 127)) matching kvalues_nvfp4 (2 * E2M1). */
inline float ggml_e8m0_to_fp32_half(uint8_t x)
{
	const uint32_t bits = (x < 2u) ? (0x00200000u << x)
				       : (static_cast<uint32_t>(x - 1u) << 23);
	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t &d, uint8_t &m)
{
	if (j < 4) {
		d = static_cast<uint8_t>(q[j] & 63u);
		m = static_cast<uint8_t>(q[j + 4] & 63u);
	} else {
		d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
		m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
	}
}

void dequantize_row(GgmlType type, const uint8_t *row_ptr, uint64_t ne0, float *out);
int  load_tensor_f32(const TensorView *tv, std::vector<float> &out);
int  validate_matrix_tensor(const TensorView *tv, uint64_t expected_in, uint64_t expected_out);
int  validate_expert_tensor(const TensorView *tv,
			    uint64_t expected_in,
			    uint64_t expected_out,
			    uint64_t expected_experts);
int  load_conv1d_weight_f32(const TensorView *conv,
			    uint32_t ssm_conv_kernel,
			    uint32_t ssm_qkv_dim,
			    std::vector<float> &out);
int  gather_ple_ngram_embeddings(const ModelConfig &cfg,
				 const std::vector<int32_t> &tok_hist,
				 uint32_t pos,
				 uint32_t n_tokens,
				 size_t ple_layer_idx,
				 GgmlType table_type,
				 const uint8_t *table_data,
				 uint64_t table_rows,
				 size_t table_row_bytes,
				 float table_scale,
				 float *dst_out);

} /* namespace cinder */

#endif /* CINDER_ENGINE_GGML_DEQUANT_H */
