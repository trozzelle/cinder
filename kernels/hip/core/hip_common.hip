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
static constexpr uint32_t PLANE_E8M0 = 10u;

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

/* Bit-exact round-to-nearest-even FP32 -> BF16 (matches engine/ggml_dequant.h::f32_to_bf16). */
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v)
{
	const uint32_t bits = __float_as_uint(v);
	if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
		return static_cast<uint16_t>((bits >> 16) | 0x0040u);
	const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
	return static_cast<uint16_t>((bits + rounding) >> 16);
}

/* Bit-exact IEEE/OCP FP8 E4M3FN -> FP32 decoder (matches engine/quant_format.cpp). */
__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b)
{
	const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
	const uint32_t e = static_cast<uint32_t>((b >> 3) & 0x0Fu);
	const uint32_t m = static_cast<uint32_t>(b & 0x07u);
	if (e == 0u) {
		const float val = static_cast<float>(m) * (1.0f / 512.0f);
		return (s != 0u) ? -val : val;
	}
	if (e == 15u && m == 7u)
		return __uint_as_float(s | 0x7FC00000u);
	return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

/*
 * Branchless FP32 -> OCP FP8 E4M3FN (bias 7, max +/-448, no infinities).
 * Round-to-nearest-even; magnitudes that round past 448 (including +/-inf)
 * saturate to 0x7E / 0xFE, so finite inputs never encode NaN. NaN inputs
 * propagate as 0x7F / 0xFF.
 */
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float v)
{
	const uint32_t u    = __float_as_uint(v);
	const uint32_t sign = (u >> 24) & 0x80u;
	const uint32_t a    = u & 0x7FFFFFFFu;
	if (a > 0x7F800000u)
		return static_cast<uint8_t>(sign | 0x7Fu);
	if (a < 0x3C800000u) {
		const uint32_t sub = static_cast<uint32_t>(rintf(__uint_as_float(a) * 512.0f));
		return static_cast<uint8_t>(sign | sub);
	}
	const uint32_t rnd  = a + 0x7FFFFu + ((a >> 20) & 1u);
	const uint32_t nrm  = (rnd - 0x3C000000u) >> 20;
	const uint32_t code = (nrm > 0x7Eu) ? 0x7Eu : nrm;
	return static_cast<uint8_t>(sign | code);
}

/* KV cache FP8 encoder: NaN maps to 0x00 (+0.0) so unmasked/stale values never poison softmax; +/-Inf saturate to +/-448. */
__device__ __forceinline__ uint8_t kv_f32_to_fp8_e4m3fn(float v)
{
	if ((__float_as_uint(v) & 0x7FFFFFFFu) > 0x7F800000u)
		return 0x00u;
	return f32_to_fp8_e4m3fn(v);
}

/* Recurrent state element load/store supporting live FP32 (is_bf16 == 0) and live BF16 (is_bf16 != 0). */
__device__ __forceinline__ float state_load_f32(const uint8_t *base,
						uint64_t       elem_idx,
						uint32_t       is_bf16)
{
	if (is_bf16 != 0u)
		return bf16_bits_to_f32(reinterpret_cast<const uint16_t *>(base)[elem_idx]);
	return reinterpret_cast<const float *>(base)[elem_idx];
}

__device__ __forceinline__ void state_store_f32(uint8_t *base,
						uint64_t elem_idx,
						float    v,
						uint32_t is_bf16)
{
	if (is_bf16 != 0u) {
		reinterpret_cast<uint16_t *>(base)[elem_idx] = f32_to_bf16_bits(v);
		return;
	}
	reinterpret_cast<float *>(base)[elem_idx] = v;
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
 * Exact OCP MX E8M0 biased-127 exponent decoder (matches engine/quant_format.h):
 *   e == 0        -> 2^-127 (IEEE-754 FP32 subnormal 0x00400000)
 *   1 <= e <= 254 -> 2^(e - 127) (IEEE-754 FP32 normal e << 23)
 *   e == 0xFF     -> 0.0f NaN guard (rejected explicitly by validators/loaders)
 */
__device__ __forceinline__ float e8m0_to_f32(uint8_t e)
{
	if (e == 0xFFu)
		return 0.0f;
	const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
	return __uint_as_float(bits);
}

/*
 * Read element `idx` from a naturally-aligned F16 / BF16 / F32 / E8M0 plane buffer
 * (e.g. MLX Affine or FP8 per-group scales or biases) and decode directly to FP32.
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
	if (dtype == PLANE_E8M0)
		return e8m0_to_f32(base[idx]);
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
/* Paged KV (F16 / Q8_0 / Q4_0 / BF16 / F8_E4M3 / TQ4 / TQ3) layout & codecs  */
/*   Pool layout [block][kv_head][16 rows][row_bytes]; matches kv_block_pool.  */
/*   Shared by the generic paged kernels (r9700_ops.hip, hip_flash_attn.hip,   */
/*   mla_ops.hip, glm5_ops.hip) and Inkling 2 kernels (inkling2_ops.hip).      */
/* -------------------------------------------------------------------------- */

static constexpr uint32_t KV_TYPE_F16     = 0u;
static constexpr uint32_t KV_TYPE_Q8_0    = 1u;
static constexpr uint32_t KV_TYPE_Q4_0    = 2u;
static constexpr uint32_t KV_TYPE_BF16    = 3u;
static constexpr uint32_t KV_TYPE_F8_E4M3 = 4u;
static constexpr uint32_t KV_TYPE_TQ4     = 5u;
static constexpr uint32_t KV_TYPE_TQ3     = 6u;
static constexpr uint32_t KV_BLOCK_SIZE   = 16u;
static constexpr uint32_t KV_BLOCK_SHIFT  = 4u;

static constexpr uint32_t KV_TQ32_SIGN_MASK = 0x6A09E667u;
static constexpr float    KV_TQ32_INV_SQRT  = 0.17677669529663689f;

__device__ __forceinline__ bool kv_type_is_rotated(uint32_t kv_type)
{
	return kv_type == KV_TYPE_TQ4 || kv_type == KV_TYPE_TQ3;
}

__device__ __forceinline__ bool kv_type_uses_group32(uint32_t kv_type)
{
	return kv_type == KV_TYPE_Q8_0 || kv_type == KV_TYPE_Q4_0 ||
	       kv_type == KV_TYPE_TQ4 || kv_type == KV_TYPE_TQ3;
}

__device__ __forceinline__ uint32_t kv_group_bytes(uint32_t kv_type)
{
	switch (kv_type) {
	case KV_TYPE_F16:
	case KV_TYPE_BF16:    return 64u;
	case KV_TYPE_Q8_0:    return 34u;
	case KV_TYPE_F8_E4M3: return 32u;
	case KV_TYPE_Q4_0:
	case KV_TYPE_TQ4:     return 18u;
	case KV_TYPE_TQ3:     return 14u;
	default:              return 64u;
	}
}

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

__device__ __forceinline__ void kv_fwht32_local(float v[32])
{
	for (uint32_t len = 1u; len < 32u; len <<= 1) {
		const uint32_t step = len << 1;
		for (uint32_t i = 0u; i < 32u; i += step) {
			for (uint32_t j = 0u; j < len; j++) {
				const float a = v[i + j];
				const float b = v[i + j + len];
				v[i + j]       = a + b;
				v[i + j + len] = a - b;
			}
		}
	}
	for (uint32_t j = 0u; j < 32u; j++)
		v[j] *= KV_TQ32_INV_SQRT;
}

__device__ __forceinline__ void kv_rht32_forward_local(float v[32])
{
	for (uint32_t j = 0u; j < 32u; j++) {
		if (((KV_TQ32_SIGN_MASK >> j) & 1u) != 0u)
			v[j] = -v[j];
	}
	kv_fwht32_local(v);
}

__device__ __forceinline__ void kv_rht32_inverse_local(float v[32])
{
	kv_fwht32_local(v);
	for (uint32_t j = 0u; j < 32u; j++) {
		if (((KV_TQ32_SIGN_MASK >> j) & 1u) != 0u)
			v[j] = -v[j];
	}
}

__device__ __forceinline__ float kv_fwht32_wave(float x, uint32_t lane)
{
#pragma unroll
	for (int mask = 1; mask <= 16; mask <<= 1) {
		const bool  hi   = (lane & static_cast<uint32_t>(mask)) != 0u;
		const float peer = wave32_shfl_xor(x, mask);
		x                = hi ? (peer - x) : (x + peer);
	}
	return x * KV_TQ32_INV_SQRT;
}

/* Orthonormal block-32 RHT across one wave32 (all 32 lanes must participate). */
__device__ __forceinline__ float kv_rht32_forward_wave(float x, uint32_t lane)
{
	if (((KV_TQ32_SIGN_MASK >> lane) & 1u) != 0u)
		x = -x;
	return kv_fwht32_wave(x, lane);
}

__device__ __forceinline__ float kv_rht32_inverse_wave(float x, uint32_t lane)
{
	x = kv_fwht32_wave(x, lane);
	if (((KV_TQ32_SIGN_MASK >> lane) & 1u) != 0u)
		x = -x;
	return x;
}

__device__ __forceinline__ uint32_t kv_tq4_quant_idx(float z)
{
	const float az  = fabsf(z);
	uint32_t    mag = 0u;
	if (az < 1.09930f) {
		if (az < 0.52245f)
			mag = (az < 0.25825f) ? 0u : 1u;
		else
			mag = (az < 0.79960f) ? 2u : 3u;
	} else {
		if (az < 1.84350f)
			mag = (az < 1.43710f) ? 4u : 5u;
		else
			mag = (az < 2.40080f) ? 6u : 7u;
	}
	return (z < 0.0f) ? (7u - mag) : (8u + mag);
}

__device__ __forceinline__ uint32_t kv_tq3_quant_idx(float z)
{
	const float az  = fabsf(z);
	uint32_t    mag = 0u;
	if (az < 1.04995f)
		mag = (az < 0.50055f) ? 0u : 1u;
	else
		mag = (az < 1.74790f) ? 2u : 3u;
	return (z < 0.0f) ? (3u - mag) : (4u + mag);
}

__device__ __forceinline__ uint32_t kv_tq3_unpack_idx(const uint8_t *qs, uint32_t j)
{
	const uint32_t bit  = j * 3u;
	const uint32_t bi   = bit >> 3;
	const uint32_t sh   = bit & 7u;
	const uint32_t pair = static_cast<uint32_t>(qs[bi]) |
			      ((bi + 1u < 12u) ? (static_cast<uint32_t>(qs[bi + 1u]) << 8) : 0u);
	return (pair >> sh) & 7u;
}

__device__ __forceinline__ float kv_tq4_centroid(uint32_t idx)
{
	const uint32_t neg = (idx < 8u) ? 0x80000000u : 0u;
	const uint32_t m   = (idx < 8u) ? (7u - idx) : (idx - 8u);
	const float    a01 = (m & 1u) ? 0.3881f : 0.1284f;
	const float    a23 = (m & 1u) ? 0.9424f : 0.6568f;
	const float    a45 = (m & 1u) ? 1.6180f : 1.2562f;
	const float    a67 = (m & 1u) ? 2.7326f : 2.0690f;
	const float    lo  = (m & 2u) ? a23 : a01;
	const float    hi  = (m & 2u) ? a67 : a45;
	const float    mag = (m & 4u) ? hi : lo;
	return __uint_as_float(__float_as_uint(mag) ^ neg);
}

__device__ __forceinline__ float kv_tq3_centroid(uint32_t idx)
{
	const uint32_t neg = (idx < 4u) ? 0x80000000u : 0u;
	const uint32_t m   = (idx < 4u) ? (3u - idx) : (idx - 4u);
	const float    lo  = (m & 1u) ? 0.7560f : 0.2451f;
	const float    hi  = (m & 1u) ? 2.1519f : 1.3439f;
	const float    mag = (m & 2u) ? hi : lo;
	return __uint_as_float(__float_as_uint(mag) ^ neg);
}

__device__ __forceinline__ float kv_tq_prepare_block(const float *src32, float y[32], uint8_t *dst)
{
	for (uint32_t j = 0u; j < 32u; j++) {
		const float v = src32[j];
		y[j]          = isfinite(v) ? v : 0.0f;
	}
	kv_rht32_forward_local(y);
	float sum_sq = 0.0f;
	for (uint32_t j = 0u; j < 32u; j++) {
		if (!isfinite(y[j]))
			y[j] = 0.0f;
		sum_sq = fmaf(y[j], y[j], sum_sq);
	}
	const float    sigma  = sqrtf(sum_sq * (1.0f / 32.0f));
	const uint16_t d_bits = isnan(sigma) ? 0u
				: (!(sigma < 65504.0f) ? 0x7BFFu : f32_to_f16_bits(sigma));
	const float    d      = f16_bits_to_f32(d_bits);
	write_u16_le(dst, d_bits);
	return (d >= 1e-30f) ? (1.0f / d) : 0.0f;
}

/* Pack 32 floats into F16 (64 B), BF16 (64 B), F8_E4M3 (32 B), Q8_0 (34 B),
 * Q4_0 (18 B), TQ4 (18 B), or TQ3 (14 B). Matches CpuRefBackend::quantize_kv_row(). */
__device__ __forceinline__ void kv_pack_group32(uint32_t     kv_type,
						const float *src32,
						uint8_t     *dst)
{
	if (kv_type == KV_TYPE_F16) {
		for (uint32_t j = 0u; j < 32u; j++)
			write_u16_le(dst + j * 2u, f32_to_f16_bits(src32[j]));
		return;
	}
	if (kv_type == KV_TYPE_BF16) {
		for (uint32_t j = 0u; j < 32u; j++)
			write_u16_le(dst + j * 2u, f32_to_bf16_bits(src32[j]));
		return;
	}
	if (kv_type == KV_TYPE_F8_E4M3) {
		for (uint32_t j = 0u; j < 32u; j++)
			dst[j] = kv_f32_to_fp8_e4m3fn(src32[j]);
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
		return;
	}
	if (kv_type == KV_TYPE_TQ4) {
		float       y[32];
		const float id = kv_tq_prepare_block(src32, y, dst);
		uint8_t    *qs = dst + 2u;
		for (uint32_t j = 0u; j < 16u; j++) {
			const uint32_t lo = kv_tq4_quant_idx(y[j] * id);
			const uint32_t hi = kv_tq4_quant_idx(y[j + 16u] * id);
			qs[j] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
		}
		return;
	}
	if (kv_type == KV_TYPE_TQ3) {
		float       y[32];
		const float id = kv_tq_prepare_block(src32, y, dst);
		uint8_t    *qs = dst + 2u;
		for (uint32_t b = 0u; b < 12u; b++)
			qs[b] = 0u;
		for (uint32_t j = 0u; j < 32u; j++) {
			const uint32_t idx = kv_tq3_quant_idx(y[j] * id);
			const uint32_t bit = j * 3u;
			const uint32_t bi  = bit >> 3;
			const uint32_t sh  = bit & 7u;
			qs[bi] = static_cast<uint8_t>(qs[bi] | ((idx << sh) & 0xFFu));
			if (sh > 5u)
				qs[bi + 1u] = static_cast<uint8_t>(qs[bi + 1u] | (idx >> (8u - sh)));
		}
	}
}

/* Load element `d` from a packed KV row (returns rotated-domain sc * LUT[idx] for TQ4/TQ3). */
__device__ __forceinline__ float kv_load_elem(uint32_t       kv_type,
					      const uint8_t *row,
					      uint32_t       d)
{
	if (kv_type == KV_TYPE_F16)
		return read_f16_le(row + static_cast<uint64_t>(d) * 2ull);
	if (kv_type == KV_TYPE_BF16)
		return bf16_bits_to_f32(read_u16_le(row + static_cast<uint64_t>(d) * 2ull));
	if (kv_type == KV_TYPE_F8_E4M3)
		return fp8_e4m3fn_to_f32(row[d]);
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
	if (kv_type == KV_TYPE_TQ4) {
		const uint8_t *blk = row + static_cast<uint64_t>(grp) * 18ull;
		const float sc = read_f16_le(blk);
		const uint8_t b = blk[2u + (j & 15u)];
		const uint32_t nib = (j < 16u) ? (b & 0x0Fu) : (b >> 4);
		return sc * kv_tq4_centroid(nib);
	}
	if (kv_type == KV_TYPE_TQ3) {
		const uint8_t *blk = row + static_cast<uint64_t>(grp) * 14ull;
		const float sc = read_f16_le(blk);
		return sc * kv_tq3_centroid(kv_tq3_unpack_idx(blk + 2u, j));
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

#include "hip/core/hip_wmma.hip"

#endif /* CINDER_HIP_COMMON_HIP */
