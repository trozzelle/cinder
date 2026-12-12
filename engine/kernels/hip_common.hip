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

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Native FP8 m16n8k16 WMMA is HIP/gfx1201-only for now; CUDA routes FP8 through *_wmma_f16. */
#define CINDER_HAS_NATIVE_FP8_WMMA 0

using gpu_f16  = __half;
using gpu_bf16 = __nv_bfloat16;

#define gpu_memcpy memcpy

__device__ __forceinline__ gpu_f16 gpu_f16_from_f32(float v)
{
	return __float2half_rn(v);
}

__device__ __forceinline__ float gpu_f16_to_f32(gpu_f16 h)
{
	return __half2float(h);
}

__device__ __forceinline__ gpu_f16 gpu_f16_from_bits(uint16_t b)
{
	return __ushort_as_half(b);
}

/*
 * Work around a ptxas 12.8 codegen bug where cvt.rn.{f16,bf16}.f32 feeding a
 * byte store (st.global.u8, e.g. write_u16_le) is miscompiled into
 * F2I.U8.F16.TRUNC.NTZ (numeric float-to-u8 truncation) instead of storing the
 * low 8 raw bits. A mov.b16 barrier breaks ptxas's float-type tracking with
 * zero extra SASS instructions.
 */
__device__ __forceinline__ uint16_t gpu_f16_to_bits(gpu_f16 h)
{
	uint16_t bits;
	asm("mov.b16 %0, %1;" : "=h"(bits) : "h"(__half_as_ushort(h)));
	return bits;
}

__device__ __forceinline__ gpu_f16 gpu_f16_add(gpu_f16 a, gpu_f16 b)
{
	return __hadd(a, b);
}

__device__ __forceinline__ gpu_bf16 gpu_bf16_from_f32(float v)
{
	return __float2bfloat16(v);
}

__device__ __forceinline__ uint16_t gpu_bf16_to_bits(gpu_bf16 h)
{
	uint16_t bits;
	asm("mov.b16 %0, %1;" : "=h"(bits) : "h"(__bfloat16_as_ushort(h)));
	return bits;
}

__device__ __forceinline__ gpu_bf16 gpu_bf16_from_bits(uint16_t b)
{
	return __ushort_as_bfloat16(b);
}

template <typename T>
__device__ __forceinline__ T gpu_shfl(T v, int src)
{
	return __shfl_sync(0xffffffffu, v, src, 32);
}

template <typename T>
__device__ __forceinline__ T gpu_shfl_down(T v, int delta)
{
	return __shfl_down_sync(0xffffffffu, v, delta, 32);
}

template <typename T>
__device__ __forceinline__ T gpu_shfl_xor(T v, int mask)
{
	return __shfl_xor_sync(0xffffffffu, v, mask, 32);
}
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#define CINDER_HAS_NATIVE_FP8_WMMA 1

using gpu_f16  = _Float16;
using gpu_bf16 = __bf16;

#define gpu_memcpy __builtin_memcpy

__device__ __forceinline__ gpu_f16 gpu_f16_from_f32(float v)
{
	return static_cast<_Float16>(v);
}

__device__ __forceinline__ float gpu_f16_to_f32(gpu_f16 h)
{
	return static_cast<float>(h);
}

__device__ __forceinline__ gpu_f16 gpu_f16_from_bits(uint16_t b)
{
	return __builtin_bit_cast(_Float16, b);
}

__device__ __forceinline__ uint16_t gpu_f16_to_bits(gpu_f16 h)
{
	return __builtin_bit_cast(uint16_t, h);
}

__device__ __forceinline__ gpu_f16 gpu_f16_add(gpu_f16 a, gpu_f16 b)
{
	return a + b;
}

__device__ __forceinline__ gpu_bf16 gpu_bf16_from_f32(float v)
{
	return static_cast<__bf16>(v);
}

__device__ __forceinline__ uint16_t gpu_bf16_to_bits(gpu_bf16 h)
{
	return __builtin_bit_cast(uint16_t, h);
}

__device__ __forceinline__ gpu_bf16 gpu_bf16_from_bits(uint16_t b)
{
	return __builtin_bit_cast(__bf16, b);
}

template <typename T>
__device__ __forceinline__ T gpu_shfl(T v, int src)
{
	return __shfl(v, src, 32);
}

template <typename T>
__device__ __forceinline__ T gpu_shfl_down(T v, int delta)
{
	return __shfl_down(v, delta, 32);
}

template <typename T>
__device__ __forceinline__ T gpu_shfl_xor(T v, int mask)
{
	return __shfl_xor(v, mask, 32);
}
#endif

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
#ifdef __CUDACC__
	return gpu_f16_to_bits(__float2half_rn(v));
#else
	return __half_as_ushort(__float2half_rn(v));
#endif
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
	v += gpu_shfl_down(v, 16);
	v += gpu_shfl_down(v,  8);
	v += gpu_shfl_down(v,  4);
	v += gpu_shfl_down(v,  2);
	v += gpu_shfl_down(v,  1);
	return v;
}

/* Wave32 reduction broadcast to all 32 lanes (matches Metal simd_sum) */
__device__ __forceinline__ float wave32_sum_all(float v)
{
	v = wave32_sum(v);
	return gpu_shfl(v, 0);
}

/* Wave32 4-lane butterfly reduction (lanes 4*r + 0..3 sum into all 4 lanes via gpu_shfl_xor) */
__device__ __forceinline__ float wave32_sum4(float v)
{
	v += gpu_shfl_xor(v, 2);
	v += gpu_shfl_xor(v, 1);
	return v;
}

/* Wave32 butterfly reduction via gpu_shfl_xor (all 32 lanes receive the sum) */
__device__ __forceinline__ float warp_sum_32(float v)
{
	v += gpu_shfl_xor(v, 16);
	v += gpu_shfl_xor(v,  8);
	v += gpu_shfl_xor(v,  4);
	v += gpu_shfl_xor(v,  2);
	v += gpu_shfl_xor(v,  1);
	return v;
}

/* Wave32 max: valid in lane 0 */
__device__ __forceinline__ float wave32_max(float v)
{
	v = fmaxf(v, gpu_shfl_down(v, 16));
	v = fmaxf(v, gpu_shfl_down(v,  8));
	v = fmaxf(v, gpu_shfl_down(v,  4));
	v = fmaxf(v, gpu_shfl_down(v,  2));
	v = fmaxf(v, gpu_shfl_down(v,  1));
	return v;
}

/*
 * Wave32 (value, index) argmax with a lowest-index tie-break: every lane passes its candidate and every
 * lane receives the wave's winner (butterfly over gpu_shfl_xor). For finite keys the comparator is
 * associative, so the winner is the first maximum of an ascending-index scan. All 32 lanes must call it
 * together.
 */
__device__ __forceinline__ void wave32_argmax_lowidx(float &v, uint32_t &idx)
{
#pragma unroll
	for (int mask = 16; mask > 0; mask >>= 1) {
		const float    ov = gpu_shfl_xor(v, mask);
		const uint32_t oi = gpu_shfl_xor(idx, mask);
		if (ov > v || (ov == v && oi < idx)) {
			v   = ov;
			idx = oi;
		}
	}
}

/*
 * Wave32 exchange with lane (lane ^ lane_mask): every one of the 32 lanes must participate.
 * On RDNA 3/4 (gfx11/gfx12), compile-time power-of-2 XOR masks 1/2/4/8/16 compile to 1-cycle
 * VALU DPP / permlane16 / permlanex16 instructions (zero ds_bpermute / zero s_wait_dscnt).
 * All cases use bound_ctrl = true: a lane whose source lane is inactive (exec-masked) reads 0, and no
 * case reads inactive lanes (fetch-inactive off). Callers keep the wave converged, so this only
 * fixes the divergent behaviour to be identical across the DPP and permlane forms.
 */
__device__ __forceinline__ float wave32_shfl_xor(float v, int lane_mask)
{
#if !defined(__CUDACC__) && (defined(__GFX11__) || defined(__GFX12__))
	const uint32_t u = __float_as_uint(v);
	uint32_t       r;
	switch (lane_mask) {
	case 1:
		r = static_cast<uint32_t>(
			__builtin_amdgcn_mov_dpp(static_cast<int>(u), 0xb1, 0xf, 0xf, true));
		return __uint_as_float(r);
	case 2:
		r = static_cast<uint32_t>(
			__builtin_amdgcn_mov_dpp(static_cast<int>(u), 0x4e, 0xf, 0xf, true));
		return __uint_as_float(r);
	case 4:
		r = static_cast<uint32_t>(
			__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, true));
		return __uint_as_float(r);
	case 8:
		r = static_cast<uint32_t>(
			__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, true));
		return __uint_as_float(r);
	case 16:
		r = static_cast<uint32_t>(
			__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, true));
		return __uint_as_float(r);
	default:
		break;
	}
#endif
	return gpu_shfl_xor(v, lane_mask);
}

/* Wave32 arbitrary lane read: every one of the 32 lanes must participate */
__device__ __forceinline__ uint32_t wave32_shfl(uint32_t v, int src_lane)
{
	return static_cast<uint32_t>(gpu_shfl(static_cast<int>(v), src_lane));
}

__device__ __forceinline__ float wave32_shfl(float v, int src_lane)
{
	return gpu_shfl(v, src_lane);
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
/* Paged KV (F16 / Q8_0 / Q4_0) layout & row codecs                           */
/*   Pool layout [block][kv_head][16 rows][row_bytes]; a row holds one head's  */
/*   head_dim elements as F16, GGML Q8_0 (34-byte groups of 32) or GGML Q4_0   */
/*   (18-byte groups of 32, split-half nibbles), matching quantize_kv_row.     */
/*   Shared by the generic paged kernels (r9700_ops.hip, hip_flash_attn.hip)   */
/*   and the Inkling 2 kernels (inkling2_ops.hip).                             */
/* -------------------------------------------------------------------------- */

static constexpr uint32_t KV_TYPE_F16    = 0u;
static constexpr uint32_t KV_TYPE_Q8_0   = 1u;
static constexpr uint32_t KV_TYPE_Q4_0   = 2u;
static constexpr uint32_t KV_BLOCK_SIZE  = 16u;
static constexpr uint32_t KV_BLOCK_SHIFT = 4u;

__device__ __forceinline__ uint64_t kv_pool_row_offset(uint32_t phys_blk,
						       uint32_t kvh,
						       uint32_t off_in_blk,
						       uint32_t n_kv_heads,
						       uint32_t row_bytes)
{
	return (static_cast<uint64_t>(phys_blk) * static_cast<uint64_t>(n_kv_heads) +
		static_cast<uint64_t>(kvh)) *
		       (static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(row_bytes)) +
	       static_cast<uint64_t>(off_in_blk) * static_cast<uint64_t>(row_bytes);
}

/* Pack 32 floats into F16 (64 B), Q8_0 (34 B), or Q4_0 (18 B split-half nibbles).
 * Matches CpuRefBackend::quantize_kv_row() rounding & scale math identically. */
__device__ __forceinline__ void kv_pack_group32(uint32_t     kv_type,
						const float *src32,
						uint8_t     *dst)
{
	if (kv_type == KV_TYPE_F16) {
		for (uint32_t j = 0u; j < 32u; j++)
			write_u16_le(dst + j * 2u, f32_to_f16_bits(src32[j]));
		return;
	}
	if (kv_type == KV_TYPE_Q8_0) {
		float amax = 0.0f;
		for (uint32_t j = 0u; j < 32u; j++) {
			const float a = fabsf(src32[j]);
			if (a > amax)
				amax = a;
		}
		const float d  = amax / 127.0f;
		const float id = (fabsf(d) >= 1e-30f) ? (1.0f / d) : 0.0f;
		write_u16_le(dst, f32_to_f16_bits(d));
		int8_t *qs = reinterpret_cast<int8_t *>(dst + 2u);
		for (uint32_t j = 0u; j < 32u; j++) {
			float scaled = src32[j] * id;
			if (!isfinite(scaled))
				scaled = 0.0f;
			else
				scaled = fminf(fmaxf(scaled, -127.0f), 127.0f);
			int32_t q = static_cast<int32_t>(rintf(scaled));
			if (q < -127)
				q = -127;
			else if (q > 127)
				q = 127;
			qs[j] = static_cast<int8_t>(q);
		}
		return;
	}
	if (kv_type == KV_TYPE_Q4_0) {
		float amax = 0.0f;
		float amax_signed = 0.0f;
		for (uint32_t j = 0u; j < 32u; j++) {
			const float a = fabsf(src32[j]);
			if (a > amax) {
				amax = a;
				amax_signed = src32[j];
			}
		}
		const float d  = amax_signed / -8.0f;
		const float id = (fabsf(d) >= 1e-30f) ? (1.0f / d) : 0.0f;
		write_u16_le(dst, f32_to_f16_bits(d));
		uint8_t *qs = dst + 2u;
		for (uint32_t j = 0u; j < 16u; j++) {
			const float f0 = src32[j] * id + 8.5f;
			const float f1 = src32[j + 16u] * id + 8.5f;
			const int32_t lo = !(f0 > 0.0f) ? 0 : ((f0 >= 15.0f) ? 15 : static_cast<int32_t>(f0));
			const int32_t hi = !(f1 > 0.0f) ? 0 : ((f1 >= 15.0f) ? 15 : static_cast<int32_t>(f1));
			qs[j] = static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
		}
	}
}

__device__ __forceinline__ float kv_load_elem(uint32_t       kv_type,
					      const uint8_t *row,
					      uint32_t       d)
{
	if (kv_type == KV_TYPE_F16)
		return read_f16_le(row + static_cast<uint64_t>(d) * 2ull);
	const uint32_t grp = d >> 5;
	const uint32_t j   = d & 31u;
	if (kv_type == KV_TYPE_Q8_0) {
		const uint8_t *blk = row + static_cast<uint64_t>(grp) * 34ull;
		const float sc = read_f16_le(blk);
		const int32_t q = static_cast<int32_t>(static_cast<int8_t>(blk[2u + j]));
		return sc * static_cast<float>(q);
	}
	if (kv_type == KV_TYPE_Q4_0) {
		const uint8_t *blk = row + static_cast<uint64_t>(grp) * 18ull;
		const float sc = read_f16_le(blk);
		const uint8_t b = blk[2u + (j & 15u)];
		const uint32_t nib = (j < 16u) ? (b & 0x0Fu) : (b >> 4);
		return sc * static_cast<float>(static_cast<int32_t>(nib) - 8);
	}
	return 0.0f;
}

/* -------------------------------------------------------------------------- */
/* Shared radix-select / wave32 threadgroup scan primitives (DSA & QSA)       */
/* -------------------------------------------------------------------------- */

static constexpr uint32_t CINDER_SELECT_RADIX_BINS = 256u;

/* Monotone map of a float onto uint32 (larger float, larger key); -0 equals +0 and NaN ranks lowest. */
__device__ __forceinline__ uint32_t cinder_ordered_float_key(float v)
{
	uint32_t u = __float_as_uint(v);
	if ((u & 0x7FFFFFFFu) > 0x7F800000u)
		u = 0xFF800000u; /* NaN -> -INFINITY */
	if (u == 0x80000000u)
		u = 0u; /* -0.0 -> +0.0 */
	return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/*
 * Exclusive prefix sum of a 0/1 predicate across a workgroup of up to 8 wave32 warps (blockDim.x <= 256,
 * multiple of 32). Uses wave32 __ballot + __popc and an 8-word LDS table (2 barriers total).
 */
__device__ __forceinline__ uint32_t cinder_tg_excl_scan_bit(bool      pred,
							    uint32_t *sh_warp_tot,
							    uint32_t  wave,
							    uint32_t  lane,
							    uint32_t  n_waves,
							    uint32_t &total)
{
#ifdef __CUDACC__
	const uint32_t mask        = __ballot_sync(0xFFFFFFFFu, pred ? 1 : 0);
#else
	const uint32_t mask        = static_cast<uint32_t>(__ballot(pred ? 1 : 0));
#endif
	const uint32_t before_mask = (1u << lane) - 1u;
	const uint32_t in_wave_ex  = static_cast<uint32_t>(__popc(mask & before_mask));
	const uint32_t wave_tot    = static_cast<uint32_t>(__popc(mask));
	if (lane == 0u)
		sh_warp_tot[wave] = wave_tot;
	__syncthreads();
	uint32_t off = 0u;
	uint32_t tot = 0u;
	for (uint32_t w = 0u; w < n_waves; w++) {
		if (w < wave)
			off += sh_warp_tot[w];
		tot += sh_warp_tot[w];
	}
	total = tot;
	__syncthreads();
	return off + in_wave_ex;
}

/* -------------------------------------------------------------------------- */
/* RDNA 4 (gfx1201) wave32 matrix-core engine shared by every kernel module   */
/* -------------------------------------------------------------------------- */

#include "hip_wmma.hip"

#endif /* CINDER_HIP_COMMON_HIP */
