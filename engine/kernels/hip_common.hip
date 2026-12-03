/*
 * Cinder: engine/kernels/hip_common.hip
 *
 * Shared HIP 7 (gfx1201, RDNA 4, Wave32) constants, numeric conversions,
 * wave32 shuffle reductions, and multi-plane scalar readers included by
 * per-format quantization kernel modules and core model kernels. It also pulls
 * in hip_wmma.hip, the shared 16x16x16 WMMA matrix-core engine (64x64x32 LDS
 * tiles, dense and token-grouped MoE block drivers) behind the *_wmma kernels.
 */
#ifndef CINDER_HIP_COMMON_HIP
#define CINDER_HIP_COMMON_HIP

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

/* -------------------------------------------------------------------------- */
/* GGML type ID constants & PlaneDtype scalar tags                            */
/* -------------------------------------------------------------------------- */

static constexpr uint32_t GGML_F32    = 0u;
static constexpr uint32_t GGML_F16    = 1u;
static constexpr uint32_t GGML_Q4_0   = 2u;
static constexpr uint32_t GGML_Q5_0   = 6u;
static constexpr uint32_t GGML_Q5_1   = 7u;
static constexpr uint32_t GGML_Q8_0   = 8u;
static constexpr uint32_t GGML_Q4_K   = 12u;
static constexpr uint32_t GGML_Q5_K   = 13u;
static constexpr uint32_t GGML_Q6_K   = 14u;
static constexpr uint32_t GGML_IQ4_NL = 20u;
static constexpr uint32_t GGML_BF16   = 30u;
static constexpr uint32_t GGML_NVFP4  = 40u;

/* Matches cinder::PlaneDtype in engine/model_config.h */
static constexpr uint32_t PLANE_F32  = 1u;
static constexpr uint32_t PLANE_F16  = 2u;
static constexpr uint32_t PLANE_BF16 = 3u;

static constexpr uint32_t MATMUL_TILE_T = 8u;

__device__ static constexpr int8_t kvalues_iq4nl[16] = {
	-127, -104, -83, -65, -49, -35, -22, -10,
	   1,   13,  25,  38,  53,  69,  89, 113
};

/* E2M1 code points doubled so they are exact integers (NVFP4); matches cinder::kvalues_nvfp4. */
__device__ static constexpr int8_t kvalues_nvfp4[16] = {
	0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

/* -------------------------------------------------------------------------- */
/* Bit-exact float conversions & little-endian loads/stores                   */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits)
{
	return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v)
{
	return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits)
{
	return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t read_u16_le(const uint8_t *p)
{
	return static_cast<uint16_t>(p[0]) |
	       static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t read_u32_le(const uint8_t *p)
{
	return static_cast<uint32_t>(p[0]) |
	       (static_cast<uint32_t>(p[1]) << 8) |
	       (static_cast<uint32_t>(p[2]) << 16) |
	       (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float read_f16_le(const uint8_t *p)
{
	return f16_bits_to_f32(read_u16_le(p));
}

/*
 * UE4M3 (unsigned, 4-bit exponent, 3-bit mantissa, bias 7) NVFP4 sub-block scale, halved to
 * compensate for the doubled E2M1 table. 0x00 and 0x7F (NaN) decode to 0; exponent 0 is
 * subnormal (man * 2^-9). Bit-identical to cinder::ue4m3_to_f32 (engine/ggml_dequant.h).
 */
__device__ __forceinline__ float ue4m3_to_f32(uint8_t x)
{
	if (x == 0u || x == 0x7Fu)
		return 0.0f;
	const uint32_t e = (static_cast<uint32_t>(x) >> 3) & 0xFu;
	const uint32_t m = static_cast<uint32_t>(x) & 7u;
	if (e == 0u)
		return static_cast<float>(m) * (1.0f / 1024.0f);
	return __uint_as_float(((e + 119u) << 23) | (m << 20));
}

__device__ __forceinline__ void write_u16_le(uint8_t *p, uint16_t v)
{
	p[0] = static_cast<uint8_t>(v & 0xFFu);
	p[1] = static_cast<uint8_t>(v >> 8);
}

/*
 * Read element `idx` from a naturally-aligned F16 / BF16 / F32 plane buffer
 * (e.g. MLX Affine per-group scales or biases) and decode directly to FP32.
 */
__device__ __forceinline__ float read_plane_scalar_f32(const uint8_t *base,
						       uint32_t       dtype,
						       uint64_t       idx)
{
	if (dtype == PLANE_F16)
		return f16_bits_to_f32(reinterpret_cast<const uint16_t *>(base)[idx]);
	if (dtype == PLANE_BF16)
		return bf16_bits_to_f32(reinterpret_cast<const uint16_t *>(base)[idx]);
	if (dtype == PLANE_F32)
		return reinterpret_cast<const float *>(base)[idx];
	return 0.0f;
}

__device__ __forceinline__ void get_scale_min_k4(uint32_t j,
						 const uint8_t *q,
						 uint8_t &d,
						 uint8_t &m)
{
	if (j < 4u) {
		d = static_cast<uint8_t>(q[j] & 63u);
		m = static_cast<uint8_t>(q[j + 4u] & 63u);
	} else {
		d = static_cast<uint8_t>((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
		m = static_cast<uint8_t>((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
	}
}

/* -------------------------------------------------------------------------- */
/* Scalar activations & Wave32 shuffle reductions                             */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ float silu_f32(float x)
{
	return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x)
{
	if (x > 20.0f)
		return x;
	if (x < -20.0f)
		return expf(x);
	return logf(1.0f + expf(x));
}

/* Wave32 reduction: valid in lane 0 */
__device__ __forceinline__ float wave32_sum(float v)
{
	v += __shfl_down(v, 16, 32);
	v += __shfl_down(v,  8, 32);
	v += __shfl_down(v,  4, 32);
	v += __shfl_down(v,  2, 32);
	v += __shfl_down(v,  1, 32);
	return v;
}

/* Wave32 reduction broadcast to all 32 lanes (matches Metal simd_sum) */
__device__ __forceinline__ float wave32_sum_all(float v)
{
	v = wave32_sum(v);
	return __shfl(v, 0, 32);
}

/* Wave32 butterfly reduction via __shfl_xor (all 32 lanes receive the sum) */
__device__ __forceinline__ float warp_sum_32(float v)
{
	v += __shfl_xor(v, 16, 32);
	v += __shfl_xor(v,  8, 32);
	v += __shfl_xor(v,  4, 32);
	v += __shfl_xor(v,  2, 32);
	v += __shfl_xor(v,  1, 32);
	return v;
}

/* Wave32 max: valid in lane 0 */
__device__ __forceinline__ float wave32_max(float v)
{
	v = fmaxf(v, __shfl_down(v, 16, 32));
	v = fmaxf(v, __shfl_down(v,  8, 32));
	v = fmaxf(v, __shfl_down(v,  4, 32));
	v = fmaxf(v, __shfl_down(v,  2, 32));
	v = fmaxf(v, __shfl_down(v,  1, 32));
	return v;
}

/*
 * Wave32 (value, index) argmax with a lowest-index tie-break: every lane passes its candidate and every
 * lane receives the wave's winner (butterfly over __shfl_xor). For finite keys the comparator is
 * associative, so the winner is the first maximum of an ascending-index scan. All 32 lanes must call it
 * together.
 */
__device__ __forceinline__ void wave32_argmax_lowidx(float &v, uint32_t &idx)
{
#pragma unroll
	for (int mask = 16; mask > 0; mask >>= 1) {
		const float    ov = __shfl_xor(v, mask, 32);
		const uint32_t oi = __shfl_xor(idx, mask, 32);
		if (ov > v || (ov == v && oi < idx)) {
			v   = ov;
			idx = oi;
		}
	}
}

/* Wave32 exchange with lane (lane ^ lane_mask): every one of the 32 lanes must participate */
__device__ __forceinline__ float wave32_shfl_xor(float v, int lane_mask)
{
	return __shfl_xor(v, lane_mask, 32);
}

/* Wave32 arbitrary lane read: every one of the 32 lanes must participate */
__device__ __forceinline__ uint32_t wave32_shfl(uint32_t v, int src_lane)
{
	return static_cast<uint32_t>(__shfl(static_cast<int>(v), src_lane, 32));
}

__device__ __forceinline__ float wave32_shfl(float v, int src_lane)
{
	return __shfl(v, src_lane, 32);
}

/*
 * In-register orthonormal 128-point Sylvester Walsh-Hadamard transform across one wave32.
 * Lane l holds elements 4 * l + i (i = 0..3): the two low index bits are butterflied inside the
 * lane, the five high bits across lanes (xor masks 1, 2, 4, 8, 16), in the same bit order as the
 * CPU reference exl3_fwht_128, then every element is scaled by 1 / sqrt(128). All 32 lanes of
 * the wave must call it together; no barrier, no LDS.
 */
__device__ __forceinline__ void wave32_fwht_128(float v[4])
{
	const uint32_t lane = threadIdx.x & 31u;

	/* Stage 1 (index bit 0) and stage 2 (index bit 1) inside the lane */
	const float a0 = v[0] + v[1], b0 = v[0] - v[1];
	const float a1 = v[2] + v[3], b1 = v[2] - v[3];
	v[0] = a0 + a1;
	v[2] = a0 - a1;
	v[1] = b0 + b1;
	v[3] = b0 - b1;

	/* Stages 3..7 (index bits 2..6) across lanes: the upper lane of each pair gets peer - own */
#pragma unroll
	for (int mask = 1; mask <= 16; mask <<= 1) {
		const bool hi = (lane & static_cast<uint32_t>(mask)) != 0u;
#pragma unroll
		for (int i = 0; i < 4; i++) {
			const float peer = wave32_shfl_xor(v[i], mask);
			v[i]             = hi ? (peer - v[i]) : (v[i] + peer);
		}
	}

	constexpr float kInvSqrt128 = 0.08838834764831844f; /* 1 / sqrt(128) */
#pragma unroll
	for (int i = 0; i < 4; i++)
		v[i] *= kInvSqrt128;
}

/* -------------------------------------------------------------------------- */
/* RDNA 4 (gfx1201) wave32 matrix-core engine shared by every kernel module   */
/* -------------------------------------------------------------------------- */

#include "hip_wmma.hip"

#endif /* CINDER_HIP_COMMON_HIP */
