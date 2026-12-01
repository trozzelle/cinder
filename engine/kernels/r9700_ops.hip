/*
 * Cinder Stage 2b.1 / 2b.2: engine/kernels/r9700_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 device kernels
 * matching the exact numerical contract of CpuRefBackend and MetalBackend:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 (hybrid Gated DeltaNet linear + gated full attention)
 *   - Qwen3.5/3.6 MoE (qwen35moe: routed top-K + sigmoid-gated shared expert + MTP)
 *   - Qwen3.8-Flash-Next (qwen4exp: mHC 4-stream + QSA sparse indexer + PLE + Q5_1 MoE + MTP)
 *   - 11 GGML quant types: F32, F16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, BF16
 *   - Zero-replay per-token recurrent state ring (DeltaNet + PLE)
 *
 * Compiled offline to HSACO:
 *   scripts/cinder-hipcc.sh --genco --offload-arch=gfx1201 -O3 \
 *       engine/kernels/r9700_ops.hip -o build/engine/r9700_ops.hsaco
 *
 * Hardware invariants:
 *   - Wave32 reductions exclusively via __shfl_down / __shfl (width 32).
 *   - Zero system-scope PCIe atomics on host-mapped TB5 memory.
 *   - All kernels are extern "C" with plain scalar/pointer arguments for
 *     portable hipModuleGetFunction / hipModuleLaunchKernel ABI.
 */

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

/* -------------------------------------------------------------------------- */
/* GGML type constants & device math / bit-exact conversion helpers           */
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
static constexpr uint32_t GGML_IQ4_NL      = 20u;
static constexpr uint32_t GGML_BF16        = 30u;
static constexpr uint32_t GGML_MLX_Q4_G32  = 100u;
static constexpr uint32_t GGML_MLX_Q4_G64  = 101u;
static constexpr uint32_t GGML_MLX_Q4_G128 = 102u;
static constexpr uint32_t GGML_MLX_Q8_G32  = 103u;
static constexpr uint32_t GGML_MLX_Q8_G64  = 104u;
static constexpr uint32_t GGML_MLX_Q8_G128 = 105u;

static constexpr uint32_t KV_TYPE_F16    = 0u;
static constexpr uint32_t KV_TYPE_Q8_0   = 1u;
static constexpr uint32_t KV_TYPE_Q4_0   = 2u;
static constexpr uint32_t KV_BLOCK_SIZE  = 16u;
static constexpr uint32_t KV_BLOCK_SHIFT = 4u;

__device__ static constexpr int8_t kvalues_iq4nl[16] = {
	-127, -104, -83, -65, -49, -35, -22, -10,
	   1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits)
{
	return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v)
{
	return __half_as_ushort(__float2half_rn(v));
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

__device__ __forceinline__ void write_u16_le(uint8_t *p, uint16_t v)
{
	p[0] = static_cast<uint8_t>(v & 0xFFu);
	p[1] = static_cast<uint8_t>(v >> 8);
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
		const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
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
		const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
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

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits)
{
	return __uint_as_float(static_cast<uint32_t>(bits) << 16);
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

/* -------------------------------------------------------------------------- */
/* Vectorized wave32 dot-product primitives (32 lanes -> valid in lane 0)     */
/* Reused identically by single-token decode matmul AND MoE routed experts!   */
/* -------------------------------------------------------------------------- */

template <uint32_t QTYPE>
__device__ __forceinline__ float dot_quant_row_wave32(const float   *x,
						      const uint8_t *wr,
						      uint32_t       K,
						      uint32_t       lane);

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_F32>(const float   *x,
								const uint8_t *wr,
								uint32_t       K,
								uint32_t       lane)
{
	const float *wf = reinterpret_cast<const float *>(wr);
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint32_t K4 = K >> 2;
		const float4 *x4 = reinterpret_cast<const float4 *>(x);
		const float4 *w4 = reinterpret_cast<const float4 *>(wf);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K4; i += 32u) {
			const float4 xv = x4[i];
			const float4 wv = w4[i];
			s0 = fmaf(xv.x, wv.x, s0);
			s1 = fmaf(xv.y, wv.y, s1);
			s2 = fmaf(xv.z, wv.z, s2);
			s3 = fmaf(xv.w, wv.w, s3);
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		for (uint32_t i = lane; i < K; i += 32u)
			sum = fmaf(x[i], wf[i], sum);
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_F16>(const float   *x,
								const uint8_t *wr,
								uint32_t       K,
								uint32_t       lane)
{
	const uint16_t *wh = reinterpret_cast<const uint16_t *>(wr);
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint32_t K4 = K >> 2;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const ushort4 *w4 = reinterpret_cast<const ushort4 *>(wh);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K4; i += 32u) {
			const float4  xv = x4[i];
			const ushort4 wv = w4[i];
			s0 = fmaf(xv.x, f16_bits_to_f32(wv.x), s0);
			s1 = fmaf(xv.y, f16_bits_to_f32(wv.y), s1);
			s2 = fmaf(xv.z, f16_bits_to_f32(wv.z), s2);
			s3 = fmaf(xv.w, f16_bits_to_f32(wv.w), s3);
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		for (uint32_t i = lane; i < K; i += 32u)
			sum = fmaf(x[i], f16_bits_to_f32(wh[i]), sum);
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_BF16>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint16_t *wb = reinterpret_cast<const uint16_t *>(wr);
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint32_t K4 = K >> 2;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const ushort4 *w4 = reinterpret_cast<const ushort4 *>(wb);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K4; i += 32u) {
			const float4  xv = x4[i];
			const ushort4 wv = w4[i];
			s0 = fmaf(xv.x, bf16_bits_to_f32(wv.x), s0);
			s1 = fmaf(xv.y, bf16_bits_to_f32(wv.y), s1);
			s2 = fmaf(xv.z, bf16_bits_to_f32(wv.z), s2);
			s3 = fmaf(xv.w, bf16_bits_to_f32(wv.w), s3);
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		for (uint32_t i = lane; i < K; i += 32u)
			sum = fmaf(x[i], bf16_bits_to_f32(wb[i]), sum);
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q4_0>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bsum = xlo.x * static_cast<float>(static_cast<int32_t>(q0 & 0x0Fu) - 8) +
				   xlo.y * static_cast<float>(static_cast<int32_t>(q1 & 0x0Fu) - 8) +
				   xhi.x * static_cast<float>(static_cast<int32_t>(q0 >> 4) - 8) +
				   xhi.y * static_cast<float>(static_cast<int32_t>(q1 >> 4) - 8);
		sum = fmaf(d, bsum, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float bsum = xb[lane] * static_cast<float>(static_cast<int32_t>(q & 0x0Fu) - 8) +
					   xb[16u + lane] * static_cast<float>(static_cast<int32_t>(q >> 4) - 8);
			sum = fmaf(d, bsum, sum);
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_IQ4_NL>(const float   *x,
								   const uint8_t *wr,
								   uint32_t       K,
								   uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bsum = xlo.x * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 & 0x0Fu])) +
				   xlo.y * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 & 0x0Fu])) +
				   xhi.x * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 >> 4])) +
				   xhi.y * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 >> 4]));
		sum = fmaf(d, bsum, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float bsum = xb[lane] * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q & 0x0Fu])) +
					   xb[16u + lane] * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q >> 4]));
			sum = fmaf(d, bsum, sum);
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q5_0>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
		const float d = read_f16_le(blk);
		const uint32_t qh = read_u32_le(blk + 2u);
		const uint16_t q16 = read_u16_le(blk + 6u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bsum = xlo.x * (static_cast<float>((q0 & 0x0Fu) | xh0_0) - 16.0f) +
				   xlo.y * (static_cast<float>((q1 & 0x0Fu) | xh0_1) - 16.0f) +
				   xhi.x * (static_cast<float>((q0 >> 4) | xh1_0) - 16.0f) +
				   xhi.y * (static_cast<float>((q1 >> 4) | xh1_1) - 16.0f);
		sum = fmaf(d, bsum, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
			const float d = read_f16_le(blk);
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t q = blk[6u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float bsum = xb[lane] * (static_cast<float>((q & 0x0Fu) | xh0) - 16.0f) +
					   xb[16u + lane] * (static_cast<float>((q >> 4) | xh1) - 16.0f);
			sum = fmaf(d, bsum, sum);
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q5_1>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
		const float d = read_f16_le(blk);
		const float m = read_f16_le(blk + 2u);
		const uint32_t qh = read_u32_le(blk + 4u);
		const uint16_t q16 = read_u16_le(blk + 8u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bq = xlo.x * static_cast<float>((q0 & 0x0Fu) | xh0_0) +
				 xlo.y * static_cast<float>((q1 & 0x0Fu) | xh0_1) +
				 xhi.x * static_cast<float>((q0 >> 4) | xh1_0) +
				 xhi.y * static_cast<float>((q1 >> 4) | xh1_1);
		const float bx = (xlo.x + xlo.y) + (xhi.x + xhi.y);
		sum = fmaf(d, bq, fmaf(m, bx, sum));
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
			const float d = read_f16_le(blk);
			const float m = read_f16_le(blk + 2u);
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t q = blk[8u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float x0 = xb[lane];
			const float x1 = xb[16u + lane];
			const float bq = x0 * static_cast<float>((q & 0x0Fu) | xh0) +
					 x1 * static_cast<float>((q >> 4) | xh1);
			sum = fmaf(d, bq, fmaf(m, x0 + x1, sum));
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q8_0>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t off    = (lane & 7u) * 4u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float d = read_f16_le(blk);
		const int8_t *qp = reinterpret_cast<const int8_t *>(blk + 2u + off);
		const float4 xv = *reinterpret_cast<const float4 *>(x + static_cast<uint64_t>(b) * 32ull + off);
		const float bdot = xv.x * static_cast<float>(qp[0]) +
				   xv.y * static_cast<float>(qp[1]) +
				   xv.z * static_cast<float>(qp[2]) +
				   xv.w * static_cast<float>(qp[3]);
		sum = fmaf(d, bdot, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float d = read_f16_le(blk);
		const int32_t q = static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane]));
		sum = fmaf(d, x[b * 32u + lane] * static_cast<float>(q), sum);
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q4_K>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb  = K >> 8;
	const uint32_t j   = lane >> 3;
	const uint32_t off = (lane & 7u) * 4u;
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 144ull;
		const float d    = read_f16_le(blk);
		const float dmin = read_f16_le(blk + 2u);
		uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * static_cast<float>(sc0);
		const float min1 = dmin * static_cast<float>(m0);
		const float d2   = d * static_cast<float>(sc1);
		const float min2 = dmin * static_cast<float>(m1);

		const uint32_t q4 = read_u32_le(blk + 16u + j * 32u + off);
		const float *xb = x + static_cast<uint64_t>(b) * 256ull + j * 64u + off;
		const float4 xv0 = *reinterpret_cast<const float4 *>(xb);
		const float4 xv1 = *reinterpret_cast<const float4 *>(xb + 32u);

		const float dot0 = xv0.x * static_cast<float>(q4 & 0x0Fu) +
				   xv0.y * static_cast<float>((q4 >> 8) & 0x0Fu) +
				   xv0.z * static_cast<float>((q4 >> 16) & 0x0Fu) +
				   xv0.w * static_cast<float>((q4 >> 24) & 0x0Fu);
		const float dot1 = xv1.x * static_cast<float>((q4 >> 4) & 0x0Fu) +
				   xv1.y * static_cast<float>((q4 >> 12) & 0x0Fu) +
				   xv1.z * static_cast<float>((q4 >> 20) & 0x0Fu) +
				   xv1.w * static_cast<float>((q4 >> 28) & 0x0Fu);
		sum = fmaf(d1, dot0, fmaf(-min1, (xv0.x + xv0.y) + (xv0.z + xv0.w), sum));
		sum = fmaf(d2, dot1, fmaf(-min2, (xv1.x + xv1.y) + (xv1.z + xv1.w), sum));
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q5_K>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb  = K >> 8;
	const uint32_t j   = lane >> 3;
	const uint32_t off = (lane & 7u) * 4u;
	const uint32_t u1  = 1u << (2u * j);
	const uint32_t u2  = 2u << (2u * j);
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 176ull;
		const float d    = read_f16_le(blk);
		const float dmin = read_f16_le(blk + 2u);
		uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * static_cast<float>(sc0);
		const float min1 = dmin * static_cast<float>(m0);
		const float d2   = d * static_cast<float>(sc1);
		const float min2 = dmin * static_cast<float>(m1);

		const uint32_t qh4 = read_u32_le(blk + 16u + off);
		const uint32_t q4  = read_u32_le(blk + 48u + j * 32u + off);

		const float *xb = x + static_cast<uint64_t>(b) * 256ull + j * 64u + off;
		const float4 xv0 = *reinterpret_cast<const float4 *>(xb);
		const float4 xv1 = *reinterpret_cast<const float4 *>(xb + 32u);

		const float dot0 =
			xv0.x * static_cast<float>((q4 & 0x0Fu)         + ((qh4 & u1)         ? 16u : 0u)) +
			xv0.y * static_cast<float>(((q4 >> 8) & 0x0Fu)  + (((qh4 >> 8) & u1)  ? 16u : 0u)) +
			xv0.z * static_cast<float>(((q4 >> 16) & 0x0Fu) + (((qh4 >> 16) & u1) ? 16u : 0u)) +
			xv0.w * static_cast<float>(((q4 >> 24) & 0x0Fu) + (((qh4 >> 24) & u1) ? 16u : 0u));
		const float dot1 =
			xv1.x * static_cast<float>(((q4 >> 4) & 0x0Fu)  + ((qh4 & u2)         ? 16u : 0u)) +
			xv1.y * static_cast<float>(((q4 >> 12) & 0x0Fu) + (((qh4 >> 8) & u2)  ? 16u : 0u)) +
			xv1.z * static_cast<float>(((q4 >> 20) & 0x0Fu) + (((qh4 >> 16) & u2) ? 16u : 0u)) +
			xv1.w * static_cast<float>(((q4 >> 28) & 0x0Fu) + (((qh4 >> 24) & u2) ? 16u : 0u));

		sum = fmaf(d1, dot0, fmaf(-min1, (xv0.x + xv0.y) + (xv0.z + xv0.w), sum));
		sum = fmaf(d2, dot1, fmaf(-min2, (xv1.x + xv1.y) + (xv1.z + xv1.w), sum));
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q6_K>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb  = K >> 8;
	const uint32_t n   = lane >> 4;
	const uint32_t off = (lane & 15u) * 2u;
	const uint32_t is  = (lane & 15u) >> 3;
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 210ull;
		const uint8_t *qlp = blk + n * 64u;
		const uint8_t *qhp = blk + 128u + n * 32u;
		const int8_t  *scp = reinterpret_cast<const int8_t *>(blk + 192u + n * 8u);
		const float    d   = read_f16_le(blk + 208u);

		const uint16_t ql0_2 = read_u16_le(qlp + off);
		const uint16_t ql1_2 = read_u16_le(qlp + 32u + off);
		const uint16_t qh_2  = read_u16_le(qhp + off);

		const uint8_t ql0a = static_cast<uint8_t>(ql0_2 & 0xFFu), ql0b = static_cast<uint8_t>(ql0_2 >> 8);
		const uint8_t ql1a = static_cast<uint8_t>(ql1_2 & 0xFFu), ql1b = static_cast<uint8_t>(ql1_2 >> 8);
		const uint8_t qha  = static_cast<uint8_t>(qh_2  & 0xFFu), qhb  = static_cast<uint8_t>(qh_2  >> 8);

		const float q1a = static_cast<float>(static_cast<int32_t>((ql0a & 0x0Fu) | (((qha >> 0) & 3u) << 4)) - 32);
		const float q1b = static_cast<float>(static_cast<int32_t>((ql0b & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32);
		const float q2a = static_cast<float>(static_cast<int32_t>((ql1a & 0x0Fu) | (((qha >> 2) & 3u) << 4)) - 32);
		const float q2b = static_cast<float>(static_cast<int32_t>((ql1b & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32);
		const float q3a = static_cast<float>(static_cast<int32_t>((ql0a >> 4)    | (((qha >> 4) & 3u) << 4)) - 32);
		const float q3b = static_cast<float>(static_cast<int32_t>((ql0b >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32);
		const float q4a = static_cast<float>(static_cast<int32_t>((ql1a >> 4)    | (((qha >> 6) & 3u) << 4)) - 32);
		const float q4b = static_cast<float>(static_cast<int32_t>((ql1b >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32);

		const float *xn = x + static_cast<uint64_t>(b) * 256ull + n * 128u + off;
		const float2 x0 = *reinterpret_cast<const float2 *>(xn +  0u);
		const float2 x1 = *reinterpret_cast<const float2 *>(xn + 32u);
		const float2 x2 = *reinterpret_cast<const float2 *>(xn + 64u);
		const float2 x3 = *reinterpret_cast<const float2 *>(xn + 96u);

		const float bsum = static_cast<float>(scp[is + 0u]) * (x0.x * q1a + x0.y * q1b) +
				   static_cast<float>(scp[is + 2u]) * (x1.x * q2a + x1.y * q2b) +
				   static_cast<float>(scp[is + 4u]) * (x2.x * q3a + x2.y * q3b) +
				   static_cast<float>(scp[is + 6u]) * (x3.x * q4a + x3.y * q4b);
		sum = fmaf(d, bsum, sum);
	}
	return wave32_sum(sum);
}

template <uint32_t G>
__device__ __forceinline__ float dot_mlx_q4_wave32(const float   *x,
						   const uint8_t *wr,
						   uint32_t       K,
						   uint32_t       lane)
{
	const uint32_t nb = K / G;
	const uint64_t blk_bytes = 8ull + static_cast<uint64_t>(G >> 1);
	const uint32_t elems_per_lane = G >> 5;
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * blk_bytes;
		const float sc = *reinterpret_cast<const float *>(blk);
		const float bi = *reinterpret_cast<const float *>(blk + 4u);
		const uint32_t *qs = reinterpret_cast<const uint32_t *>(blk + 8u);
		const float *xb = x + static_cast<uint64_t>(b) * static_cast<uint64_t>(G);

		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint32_t e = 0u; e < elems_per_lane; e++) {
			const uint32_t i = e * 32u + lane;
			const uint32_t w = qs[i >> 3];
			const uint32_t q = (w >> ((i & 7u) * 4u)) & 0xFu;
			const float xv = xb[i];
			acc_q = fmaf(xv, static_cast<float>(q), acc_q);
			acc_x += xv;
		}
		sum = fmaf(sc, acc_q, fmaf(bi, acc_x, sum));
	}
	return wave32_sum(sum);
}

template <uint32_t G>
__device__ __forceinline__ float dot_mlx_q8_wave32(const float   *x,
						   const uint8_t *wr,
						   uint32_t       K,
						   uint32_t       lane)
{
	const uint32_t nb = K / G;
	const uint64_t blk_bytes = 8ull + static_cast<uint64_t>(G);
	const uint32_t elems_per_lane = G >> 5;
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * blk_bytes;
		const float sc = *reinterpret_cast<const float *>(blk);
		const float bi = *reinterpret_cast<const float *>(blk + 4u);
		const uint8_t *qb = blk + 8u;
		const float *xb = x + static_cast<uint64_t>(b) * static_cast<uint64_t>(G);

		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint32_t e = 0u; e < elems_per_lane; e++) {
			const uint32_t i = e * 32u + lane;
			const float xv = xb[i];
			acc_q = fmaf(xv, static_cast<float>(qb[i]), acc_q);
			acc_x += xv;
		}
		sum = fmaf(sc, acc_q, fmaf(bi, acc_x, sum));
	}
	return wave32_sum(sum);
}

template <> __device__ __forceinline__ float dot_quant_row_wave32<GGML_MLX_Q4_G32>(const float *x, const uint8_t *wr, uint32_t K, uint32_t lane)  { return dot_mlx_q4_wave32<32u>(x, wr, K, lane); }
template <> __device__ __forceinline__ float dot_quant_row_wave32<GGML_MLX_Q4_G64>(const float *x, const uint8_t *wr, uint32_t K, uint32_t lane)  { return dot_mlx_q4_wave32<64u>(x, wr, K, lane); }
template <> __device__ __forceinline__ float dot_quant_row_wave32<GGML_MLX_Q4_G128>(const float *x, const uint8_t *wr, uint32_t K, uint32_t lane) { return dot_mlx_q4_wave32<128u>(x, wr, K, lane); }
template <> __device__ __forceinline__ float dot_quant_row_wave32<GGML_MLX_Q8_G32>(const float *x, const uint8_t *wr, uint32_t K, uint32_t lane)  { return dot_mlx_q8_wave32<32u>(x, wr, K, lane); }
template <> __device__ __forceinline__ float dot_quant_row_wave32<GGML_MLX_Q8_G64>(const float *x, const uint8_t *wr, uint32_t K, uint32_t lane)  { return dot_mlx_q8_wave32<64u>(x, wr, K, lane); }
template <> __device__ __forceinline__ float dot_quant_row_wave32<GGML_MLX_Q8_G128>(const float *x, const uint8_t *wr, uint32_t K, uint32_t lane) { return dot_mlx_q8_wave32<128u>(x, wr, K, lane); }

__device__ __forceinline__ float dot_quant_row_any(uint32_t       qtype,
						   const float   *x,
						   const uint8_t *wr,
						   uint32_t       K,
						   uint32_t       lane)
{
	switch (qtype) {
	case GGML_F32:         return dot_quant_row_wave32<GGML_F32>(x, wr, K, lane);
	case GGML_F16:         return dot_quant_row_wave32<GGML_F16>(x, wr, K, lane);
	case GGML_BF16:        return dot_quant_row_wave32<GGML_BF16>(x, wr, K, lane);
	case GGML_Q4_0:        return dot_quant_row_wave32<GGML_Q4_0>(x, wr, K, lane);
	case GGML_Q5_0:        return dot_quant_row_wave32<GGML_Q5_0>(x, wr, K, lane);
	case GGML_Q5_1:        return dot_quant_row_wave32<GGML_Q5_1>(x, wr, K, lane);
	case GGML_Q8_0:        return dot_quant_row_wave32<GGML_Q8_0>(x, wr, K, lane);
	case GGML_Q4_K:        return dot_quant_row_wave32<GGML_Q4_K>(x, wr, K, lane);
	case GGML_Q5_K:        return dot_quant_row_wave32<GGML_Q5_K>(x, wr, K, lane);
	case GGML_Q6_K:        return dot_quant_row_wave32<GGML_Q6_K>(x, wr, K, lane);
	case GGML_IQ4_NL:      return dot_quant_row_wave32<GGML_IQ4_NL>(x, wr, K, lane);
	case GGML_MLX_Q4_G32:  return dot_quant_row_wave32<GGML_MLX_Q4_G32>(x, wr, K, lane);
	case GGML_MLX_Q4_G64:  return dot_quant_row_wave32<GGML_MLX_Q4_G64>(x, wr, K, lane);
	case GGML_MLX_Q4_G128: return dot_quant_row_wave32<GGML_MLX_Q4_G128>(x, wr, K, lane);
	case GGML_MLX_Q8_G32:  return dot_quant_row_wave32<GGML_MLX_Q8_G32>(x, wr, K, lane);
	case GGML_MLX_Q8_G64:  return dot_quant_row_wave32<GGML_MLX_Q8_G64>(x, wr, K, lane);
	case GGML_MLX_Q8_G128: return dot_quant_row_wave32<GGML_MLX_Q8_G128>(x, wr, K, lane);
	default:               return 0.0f;
	}
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup: dequantize token_embd rows into FP32 [n_tokens, d_model]  */
/*    Grid: (n_tokens, 1, 1), Block: (256, 1, 1) (8 wave32 warps)             */
/*    If single_tok_id >= 0 (decode fast path), avoids host->device id copy.  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void embed_lookup(const uint8_t *emb_w,
					const int32_t *token_ids,
					float         *out,
					uint32_t       n_tokens,
					uint32_t       d_model,
					uint32_t       row_bytes,
					uint32_t       ggml_type,
					int32_t        single_tok_id)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_tokens)
		return;

	const uint32_t tok = (single_tok_id >= 0)
			     ? static_cast<uint32_t>(single_tok_id)
			     : static_cast<uint32_t>(token_ids[tgid]);
	const uint8_t *row = emb_w + static_cast<uint64_t>(tok) * static_cast<uint64_t>(row_bytes);
	float *dst = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(d_model);

	switch (ggml_type) {
	case GGML_F32: {
		const float *src = reinterpret_cast<const float *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = src[i];
		return;
	}
	case GGML_F16: {
		const uint16_t *src = reinterpret_cast<const uint16_t *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = f16_bits_to_f32(src[i]);
		return;
	}
	case GGML_BF16: {
		const uint16_t *src = reinterpret_cast<const uint16_t *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = bf16_bits_to_f32(src[i]);
		return;
	}
	case GGML_Q4_0: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 18ull;
				const float sc = read_f16_le(blk);
				const uint8_t q = blk[2u + lane];
				dst[b * 32u + lane]       = sc * static_cast<float>(static_cast<int32_t>(q & 0x0Fu) - 8);
				dst[b * 32u + 16u + lane] = sc * static_cast<float>(static_cast<int32_t>(q >> 4) - 8);
			}
		}
		return;
	}
	case GGML_IQ4_NL: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 18ull;
				const float sc = read_f16_le(blk);
				const uint8_t q = blk[2u + lane];
				dst[b * 32u + lane]       = sc * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q & 0x0Fu]));
				dst[b * 32u + 16u + lane] = sc * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q >> 4]));
			}
		}
		return;
	}
	case GGML_Q5_0: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 22ull;
				const float sc = read_f16_le(blk);
				const uint32_t qh = read_u32_le(blk + 2u);
				const uint8_t q = blk[6u + lane];
				const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
				dst[b * 32u + lane]       = sc * (static_cast<float>((q & 0x0Fu) | xh0) - 16.0f);
				dst[b * 32u + 16u + lane] = sc * (static_cast<float>((q >> 4) | xh1) - 16.0f);
			}
		}
		return;
	}
	case GGML_Q5_1: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 24ull;
				const float sc = read_f16_le(blk);
				const float mv = read_f16_le(blk + 2u);
				const uint32_t qh = read_u32_le(blk + 4u);
				const uint8_t q = blk[8u + lane];
				const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
				dst[b * 32u + lane]       = sc * static_cast<float>((q & 0x0Fu) | xh0) + mv;
				dst[b * 32u + 16u + lane] = sc * static_cast<float>((q >> 4) | xh1) + mv;
			}
		}
		return;
	}
	case GGML_Q8_0: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 34ull;
			const float sc = read_f16_le(blk);
			const int32_t q = static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane]));
			dst[b * 32u + lane] = sc * static_cast<float>(q);
		}
		return;
	}
	case GGML_Q4_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_groups = nb * 4u;
		for (uint32_t gj = warp; gj < total_groups; gj += n_warps) {
			const uint32_t b = gj >> 2;
			const uint32_t j = gj & 3u;
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 144ull;
			const float sc = read_f16_le(blk);
			const float dm = read_f16_le(blk + 2u);
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;

			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * static_cast<float>(sc0);
			const float min1 = dm * static_cast<float>(m0);
			const float d2   = sc * static_cast<float>(sc1);
			const float min2 = dm * static_cast<float>(m1);

			const uint8_t q = qs[j * 32u + lane];
			const uint32_t base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * static_cast<float>(q & 0x0Fu) - min1;
			dst[base + 32u + lane] = d2 * static_cast<float>(q >> 4)    - min2;
		}
		return;
	}
	case GGML_Q5_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_groups = nb * 4u;
		for (uint32_t gj = warp; gj < total_groups; gj += n_warps) {
			const uint32_t b = gj >> 2;
			const uint32_t j = gj & 3u;
			const uint8_t *blk    = row + static_cast<uint64_t>(b) * 176ull;
			const float sc        = read_f16_le(blk);
			const float dm        = read_f16_le(blk + 2u);
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh     = blk + 16u;
			const uint8_t *qs     = blk + 48u;

			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * static_cast<float>(sc0);
			const float min1 = dm * static_cast<float>(m0);
			const float d2   = sc * static_cast<float>(sc1);
			const float min2 = dm * static_cast<float>(m1);

			const uint8_t q   = qs[j * 32u + lane];
			const uint8_t qhb = qh[lane];
			const uint8_t u1  = static_cast<uint8_t>(1u << (2u * j));
			const uint8_t u2  = static_cast<uint8_t>(2u << (2u * j));
			const uint32_t q1 = static_cast<uint32_t>(q & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint32_t q2 = static_cast<uint32_t>(q >> 4)    + ((qhb & u2) ? 16u : 0u);
			const uint32_t base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * static_cast<float>(q1) - min1;
			dst[base + 32u + lane] = d2 * static_cast<float>(q2) - min2;
		}
		return;
	}
	case GGML_Q6_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_halves = nb * 2u;
		const uint32_t is = lane >> 4;
		for (uint32_t hn = warp; hn < total_halves; hn += n_warps) {
			const uint32_t b = hn >> 1;
			const uint32_t n = hn & 1u;
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 210ull;
			const uint8_t *qlp = blk + n * 64u;
			const uint8_t *qhp = blk + 128u + n * 32u;
			const int8_t  *scp = reinterpret_cast<const int8_t *>(blk + 192u + n * 8u);
			const float sc = read_f16_le(blk + 208u);

			const uint8_t ql0 = qlp[lane];
			const uint8_t ql1 = qlp[lane + 32u];
			const uint8_t qhv = qhp[lane];

			const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const uint32_t base = b * 256u + n * 128u;
			dst[base + lane +  0u] = sc * static_cast<float>(scp[is + 0u]) * static_cast<float>(q1);
			dst[base + lane + 32u] = sc * static_cast<float>(scp[is + 2u]) * static_cast<float>(q2);
			dst[base + lane + 64u] = sc * static_cast<float>(scp[is + 4u]) * static_cast<float>(q3);
			dst[base + lane + 96u] = sc * static_cast<float>(scp[is + 6u]) * static_cast<float>(q4);
		}
		return;
	}
	case GGML_MLX_Q4_G32:
	case GGML_MLX_Q4_G64:
	case GGML_MLX_Q4_G128: {
		const uint32_t G = (ggml_type == GGML_MLX_Q4_G32) ? 32u :
				   (ggml_type == GGML_MLX_Q4_G64) ? 64u : 128u;
		const uint64_t blk_bytes = 8ull + static_cast<uint64_t>(G >> 1);
		const uint32_t nb = d_model / G;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			const uint8_t *blk = row + static_cast<uint64_t>(b) * blk_bytes;
			const float sc = *reinterpret_cast<const float *>(blk);
			const float bi = *reinterpret_cast<const float *>(blk + 4u);
			const uint32_t *qs = reinterpret_cast<const uint32_t *>(blk + 8u);
			for (uint32_t i = lane; i < G; i += 32u) {
				const uint32_t q = (qs[i >> 3] >> ((i & 7u) * 4u)) & 0xFu;
				dst[b * G + i] = fmaf(static_cast<float>(q), sc, bi);
			}
		}
		return;
	}
	case GGML_MLX_Q8_G32:
	case GGML_MLX_Q8_G64:
	case GGML_MLX_Q8_G128: {
		const uint32_t G = (ggml_type == GGML_MLX_Q8_G32) ? 32u :
				   (ggml_type == GGML_MLX_Q8_G64) ? 64u : 128u;
		const uint64_t blk_bytes = 8ull + static_cast<uint64_t>(G);
		const uint32_t nb = d_model / G;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			const uint8_t *blk = row + static_cast<uint64_t>(b) * blk_bytes;
			const float sc = *reinterpret_cast<const float *>(blk);
			const float bi = *reinterpret_cast<const float *>(blk + 4u);
			const uint8_t *qb = blk + 8u;
			for (uint32_t i = lane; i < G; i += 32u)
				dst[b * G + i] = fmaf(static_cast<float>(qb[i]), sc, bi);
		}
		return;
	}
	default:
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. rmsnorm: per-row RMSNorm (supports in-place and x_elem_offset)          */
/*    Grid: (n_rows, 1, 1), Block: (128 or 256, 1, 1) (4 or 8 wave32 warps)   */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void rmsnorm(const float *x,
				   const float *w,
				   float       *out,
				   uint32_t     n_rows,
				   uint32_t     dim,
				   float        eps,
				   uint32_t     x_elem_offset)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_rows)
		return;

	const float *xr = x + static_cast<uint64_t>(x_elem_offset) +
			  static_cast<uint64_t>(tgid) * static_cast<uint64_t>(dim);
	float *yr = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(dim);

	float ss = 0.0f;
	for (uint32_t i = tid; i < dim; i += tg_size) {
		const float v = xr[i];
		ss = fmaf(v, v, ss);
	}

	ss = wave32_sum(ss);
	__shared__ float sh_sum[32];
	if (lane == 0u)
		sh_sum[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_sum[lane] : 0.0f;
		val = wave32_sum(val);
		if (lane == 0u)
			sh_sum[0] = rsqrtf(val / static_cast<float>(dim) + eps);
	}
	__syncthreads();

	const float inv = sh_sum[0];
	for (uint32_t i = tid; i < dim; i += tg_size)
		yr[i] = xr[i] * inv * w[i];
}

/* -------------------------------------------------------------------------- */
/* 3. Specialized quantized matrix multiplication kernels (all 11 types)      */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 8), 1), Block: (128, 1, 1)          */
/*    Decode (nt == 1) uses vectorized dot_quant_row_wave32<QTYPE>;           */
/*    Prefill (nt > 1) tiles up to 8 tokens per weight load.                  */
/* -------------------------------------------------------------------------- */

static constexpr uint32_t MATMUL_TILE_T = 8u;

extern "C" __global__ __launch_bounds__(128) void matmul_f32(const float   *X,
				      const uint8_t *W,
				      const float   *bias,
				      float         *Y,
				      uint32_t       n_tokens,
				      uint32_t       K,
				      uint32_t       R,
				      uint32_t       row_bytes,
				      uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wraw  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_F32>(xbase, wraw, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const float *wr = reinterpret_cast<const float *>(wraw);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = wr[i];
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + i], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_f16(const float   *X,
				      const uint8_t *W,
				      const float   *bias,
				      float         *Y,
				      uint32_t       n_tokens,
				      uint32_t       K,
				      uint32_t       R,
				      uint32_t       row_bytes,
				      uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wraw  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_F16>(xbase, wraw, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint16_t *wr = reinterpret_cast<const uint16_t *>(wraw);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = f16_bits_to_f32(wr[i]);
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + i], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_bf16(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wraw  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_BF16>(xbase, wraw, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint16_t *wr = reinterpret_cast<const uint16_t *>(wraw);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = bf16_bits_to_f32(wr[i]);
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + i], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q4_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q4_0>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float wlo0 = d * static_cast<float>(static_cast<int32_t>(q0 & 0x0Fu) - 8);
		const float wlo1 = d * static_cast<float>(static_cast<int32_t>(q1 & 0x0Fu) - 8);
		const float whi0 = d * static_cast<float>(static_cast<int32_t>(q0 >> 4) - 8);
		const float whi1 = d * static_cast<float>(static_cast<int32_t>(q1 >> 4) - 8);
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float w0 = d * static_cast<float>(static_cast<int32_t>(q & 0x0Fu) - 8);
			const float w1 = d * static_cast<float>(static_cast<int32_t>(q >> 4) - 8);
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_iq4_nl(const float   *X,
					 const uint8_t *W,
					 const float   *bias,
					 float         *Y,
					 uint32_t       n_tokens,
					 uint32_t       K,
					 uint32_t       R,
					 uint32_t       row_bytes,
					 uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_IQ4_NL>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float wlo0 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 & 0x0Fu]));
		const float wlo1 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 & 0x0Fu]));
		const float whi0 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 >> 4]));
		const float whi1 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 >> 4]));
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float w0 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q & 0x0Fu]));
			const float w1 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q >> 4]));
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q5_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_0>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
		const float d = read_f16_le(blk);
		const uint32_t qh = read_u32_le(blk + 2u);
		const uint16_t q16 = read_u16_le(blk + 6u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float wlo0 = d * (static_cast<float>((q0 & 0x0Fu) | xh0_0) - 16.0f);
		const float wlo1 = d * (static_cast<float>((q1 & 0x0Fu) | xh0_1) - 16.0f);
		const float whi0 = d * (static_cast<float>((q0 >> 4) | xh1_0) - 16.0f);
		const float whi1 = d * (static_cast<float>((q1 >> 4) | xh1_1) - 16.0f);
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
			const float d = read_f16_le(blk);
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t q = blk[6u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * (static_cast<float>((q & 0x0Fu) | xh0) - 16.0f);
			const float w1 = d * (static_cast<float>((q >> 4) | xh1) - 16.0f);
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q5_1(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_1>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
		const float d = read_f16_le(blk);
		const float m = read_f16_le(blk + 2u);
		const uint32_t qh = read_u32_le(blk + 4u);
		const uint16_t q16 = read_u16_le(blk + 8u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float wlo0 = d * static_cast<float>((q0 & 0x0Fu) | xh0_0) + m;
		const float wlo1 = d * static_cast<float>((q1 & 0x0Fu) | xh0_1) + m;
		const float whi0 = d * static_cast<float>((q0 >> 4) | xh1_0) + m;
		const float whi1 = d * static_cast<float>((q1 >> 4) | xh1_1) + m;
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
			const float d = read_f16_le(blk);
			const float m = read_f16_le(blk + 2u);
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t q = blk[8u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * static_cast<float>((q & 0x0Fu) | xh0) + m;
			const float w1 = d * static_cast<float>((q >> 4) | xh1) + m;
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q8_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q8_0>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float wv = read_f16_le(blk) * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane])));
		const uint32_t idx = b * 32u + lane;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + idx], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q4_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q4_K>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 144ull;
		const float    d      = read_f16_le(blk);
		const float    dmin   = read_f16_le(blk + 2u);
		const uint8_t *scales = blk + 4u;
		const uint8_t *qs     = blk + 16u;
		const uint64_t b_off  = static_cast<uint64_t>(b) * 256ull;

		for (uint32_t j = 0u; j < 4u; j++) {
			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uint8_t qbyte = qs[j * 32u + lane];
			const float w0 = (d * static_cast<float>(sc0)) * static_cast<float>(qbyte & 0x0Fu) -
					 (dmin * static_cast<float>(m0));
			const float w1 = (d * static_cast<float>(sc1)) * static_cast<float>(qbyte >> 4) -
					 (dmin * static_cast<float>(m1));
			const uint64_t idx0 = b_off + j * 64u + lane;
			const uint64_t idx1 = idx0 + 32ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] = fmaf(xt[idx0], w0, fmaf(xt[idx1], w1, sum[ti]));
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q5_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_K>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 176ull;
		const float    d      = read_f16_le(blk);
		const float    dmin   = read_f16_le(blk + 2u);
		const uint8_t *scales = blk + 4u;
		const uint8_t *qh     = blk + 16u;
		const uint8_t *qs     = blk + 48u;
		const uint64_t b_off  = static_cast<uint64_t>(b) * 256ull;
		const uint8_t  qhb    = qh[lane];

		uint8_t u1 = 1u;
		uint8_t u2 = 2u;
		for (uint32_t j = 0u; j < 4u; j++) {
			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uint8_t  qbyte = qs[j * 32u + lane];
			const uint32_t q1 = static_cast<uint32_t>(qbyte & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint32_t q2 = static_cast<uint32_t>(qbyte >> 4)    + ((qhb & u2) ? 16u : 0u);
			const float w0 = (d * static_cast<float>(sc0)) * static_cast<float>(q1) -
					 (dmin * static_cast<float>(m0));
			const float w1 = (d * static_cast<float>(sc1)) * static_cast<float>(q2) -
					 (dmin * static_cast<float>(m1));
			const uint64_t idx0 = b_off + j * 64u + lane;
			const uint64_t idx1 = idx0 + 32ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] = fmaf(xt[idx0], w0, fmaf(xt[idx1], w1, sum[ti]));
				}
			}
			u1 <<= 2;
			u2 <<= 2;
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q6_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q6_K>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	const uint32_t is = lane >> 4;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 210ull;
		const uint8_t *ql  = blk;
		const uint8_t *qh  = blk + 128u;
		const int8_t  *sc  = reinterpret_cast<const int8_t *>(blk + 192u);
		const float    d   = read_f16_le(blk + 208u);
		const uint64_t b_off = static_cast<uint64_t>(b) * 256ull;

		for (uint32_t n = 0u; n < 2u; n++) {
			const uint8_t *qlp = ql + n * 64u;
			const uint8_t *qhp = qh + n * 32u;
			const int8_t  *scp = sc + n * 8u;

			const uint8_t ql0 = qlp[lane];
			const uint8_t ql1 = qlp[lane + 32u];
			const uint8_t qhv = qhp[lane];

			const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const float w0 = d * static_cast<float>(scp[is + 0u]) * static_cast<float>(q1);
			const float w1 = d * static_cast<float>(scp[is + 2u]) * static_cast<float>(q2);
			const float w2 = d * static_cast<float>(scp[is + 4u]) * static_cast<float>(q3);
			const float w3 = d * static_cast<float>(scp[is + 6u]) * static_cast<float>(q4);
			const uint64_t base = b_off + n * 128ull + lane;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[base +  0ull] * w0 +
						   xt[base + 32ull] * w1 +
						   xt[base + 64ull] * w2 +
						   xt[base + 96ull] * w3;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

template <uint32_t QTYPE, uint32_t G, bool IS_Q8>
__device__ __forceinline__ void matmul_mlx_hip_impl(const float   *X,
						    const uint8_t *W,
						    const float   *bias,
						    float         *Y,
						    uint32_t       n_tokens,
						    uint32_t       K,
						    uint32_t       R,
						    uint32_t       row_bytes,
						    uint32_t       has_bias)
{
	const uint32_t n_sg = blockDim.x >> 5;
	const uint32_t sg   = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t r    = blockIdx.x * n_sg + sg;
	const uint32_t t0   = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;

	if (nt == 1u) {
		const float *xt = X + static_cast<uint64_t>(t0) * static_cast<uint64_t>(K);
		const float s = dot_quant_row_wave32<QTYPE>(xt, wr, K, lane);
		if (lane == 0u)
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = s + bv;
		return;
	}

	const uint64_t K64 = static_cast<uint64_t>(K);
	const float *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint32_t nb = K / G;
	const uint64_t blk_bytes = IS_Q8 ? (8ull + static_cast<uint64_t>(G))
					 : (8ull + static_cast<uint64_t>(G >> 1));
	const uint32_t elems_per_lane = G >> 5;

	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * blk_bytes;
		const float sc = *reinterpret_cast<const float *>(blk);
		const float bi = *reinterpret_cast<const float *>(blk + 4u);
		const uint64_t b_off = static_cast<uint64_t>(b) * static_cast<uint64_t>(G);

		if (IS_Q8) {
			const uint8_t *qb = blk + 8u;
			for (uint32_t e = 0u; e < elems_per_lane; e++) {
				const uint32_t i = e * 32u + lane;
				const float wf = fmaf(sc, static_cast<float>(qb[i]), bi);
				const uint64_t idx = b_off + static_cast<uint64_t>(i);
#pragma unroll
				for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
					if (ti < nt)
						sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + idx], wf, sum[ti]);
				}
			}
		} else {
			const uint32_t *qs = reinterpret_cast<const uint32_t *>(blk + 8u);
			for (uint32_t e = 0u; e < elems_per_lane; e++) {
				const uint32_t i = e * 32u + lane;
				const uint32_t w = qs[i >> 3];
				const uint32_t q = (w >> ((i & 7u) * 4u)) & 0xFu;
				const float wf = fmaf(sc, static_cast<float>(q), bi);
				const uint64_t idx = b_off + static_cast<uint64_t>(i);
#pragma unroll
				for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
					if (ti < nt)
						sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + idx], wf, sum[ti]);
				}
			}
		}
	}

#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

#define DEFINE_MATMUL_MLX_HIP(NAME, QTYPE, G, IS_Q8)                                 \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,             \
				const uint8_t *W,                                    \
				const float   *bias,                                 \
				float         *Y,                                    \
				uint32_t       n_tokens,                             \
				uint32_t       K,                                    \
				uint32_t       R,                                    \
				uint32_t       row_bytes,                            \
				uint32_t       has_bias)                             \
{                                                                                    \
	matmul_mlx_hip_impl<QTYPE, G, IS_Q8>(X, W, bias, Y, n_tokens, K, R, row_bytes, has_bias); \
}

DEFINE_MATMUL_MLX_HIP(matmul_mlx_q4_g32,  GGML_MLX_Q4_G32,  32u,  false)
DEFINE_MATMUL_MLX_HIP(matmul_mlx_q4_g64,  GGML_MLX_Q4_G64,  64u,  false)
DEFINE_MATMUL_MLX_HIP(matmul_mlx_q4_g128, GGML_MLX_Q4_G128, 128u, false)
DEFINE_MATMUL_MLX_HIP(matmul_mlx_q8_g32,  GGML_MLX_Q8_G32,  32u,  true)
DEFINE_MATMUL_MLX_HIP(matmul_mlx_q8_g64,  GGML_MLX_Q8_G64,  64u,  true)
DEFINE_MATMUL_MLX_HIP(matmul_mlx_q8_g128, GGML_MLX_Q8_G128, 128u, true)

/* -------------------------------------------------------------------------- */
/* 4. Full-attention prep: split_q_gate, rope_apply, kv_cache_write           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void split_q_gate(const float *q_raw,
					float       *q_out,
					float       *gate_out,
					uint32_t     n_tokens,
					uint32_t     n_heads,
					uint32_t     head_dim)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * n_heads * head_dim;
	if (gid >= total)
		return;

	const uint32_t head_idx = gid / head_dim;
	const uint32_t d        = gid % head_dim;
	const uint64_t src_base = static_cast<uint64_t>(head_idx) * static_cast<uint64_t>(2u * head_dim);
	q_out[gid]    = q_raw[src_base + d];
	gate_out[gid] = q_raw[src_base + head_dim + d];
}

__device__ __forceinline__ void rope_apply_pair(float   *vec,
						uint32_t t,
						uint32_t h,
						uint32_t i,
						uint32_t pos,
						uint32_t n_heads,
						uint32_t head_dim,
						uint32_t rotary_dim,
						float    rope_theta,
						uint32_t rope_neox)
{
	const uint32_t half_r = rotary_dim >> 1;
	const float freq = 1.0f / powf(rope_theta, 2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim));
	const float ang  = static_cast<float>(pos) * freq;
	const float c    = cosf(ang);
	const float s    = sinf(ang);

	const uint64_t base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
			       static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
	const uint32_t idx0 = (rope_neox != 0u) ? i : (2u * i);
	const uint32_t idx1 = (rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

extern "C" __global__ __launch_bounds__(256) void rope_apply(float   *vec,
				      uint32_t n_tokens,
				      uint32_t n_heads,
				      uint32_t head_dim,
				      uint32_t rotary_dim,
				      uint32_t pos,
				      float    rope_theta,
				      uint32_t rope_neox)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t half_r = rotary_dim >> 1;
	const uint32_t total  = n_tokens * n_heads * half_r;
	if (gid >= total)
		return;

	const uint32_t i  = gid % half_r;
	const uint32_t th = gid / half_r;
	const uint32_t t  = th / n_heads;
	const uint32_t h  = th % n_heads;

	rope_apply_pair(vec, t, h, i, pos + t, n_heads, head_dim, rotary_dim, rope_theta, rope_neox);
}

extern "C" __global__ __launch_bounds__(256) void rope_apply_batched(float          *vec,
					      const uint32_t *positions,
					      uint32_t        n_items,
					      uint32_t        n_heads,
					      uint32_t        head_dim,
					      uint32_t        rotary_dim,
					      float           rope_theta,
					      uint32_t        rope_neox)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t half_r = rotary_dim >> 1;
	const uint32_t total  = n_items * n_heads * half_r;
	if (gid >= total)
		return;

	const uint32_t i  = gid % half_r;
	const uint32_t th = gid / half_r;
	const uint32_t t  = th / n_heads;
	const uint32_t h  = th % n_heads;

	rope_apply_pair(vec, t, h, i, positions[t], n_heads, head_dim, rotary_dim, rope_theta, rope_neox);
}

extern "C" __global__ __launch_bounds__(256) void kv_cache_write(const float *k_in,
					  const float *v_in,
					  uint16_t    *k_cache,
					  uint16_t    *v_cache,
					  uint32_t     n_tokens,
					  uint32_t     n_kv_heads,
					  uint32_t     head_dim,
					  uint32_t     pos)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t stride = n_kv_heads * head_dim;
	const uint32_t total  = n_tokens * stride;
	if (gid >= total)
		return;

	const uint32_t t   = gid / stride;
	const uint32_t rem = gid % stride;
	const uint64_t dst = static_cast<uint64_t>(pos + t) * static_cast<uint64_t>(stride) +
			     static_cast<uint64_t>(rem);
	k_cache[dst] = f32_to_f16_bits(k_in[gid]);
	v_cache[dst] = f32_to_f16_bits(v_in[gid]);
}

extern "C" __global__ __launch_bounds__(256) void kv_cache_write_batched(const float    *k_in,
						  const float    *v_in,
						  uint16_t       *k_cache,
						  uint16_t       *v_cache,
						  const uint32_t *slot_ids,
						  const uint32_t *positions,
						  uint64_t        kv_slot_elems,
						  uint32_t        n_items,
						  uint32_t        n_kv_heads,
						  uint32_t        head_dim)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t stride = n_kv_heads * head_dim;
	const uint32_t total  = n_items * stride;
	if (gid >= total)
		return;

	const uint32_t t   = gid / stride;
	const uint32_t rem = gid % stride;
	const uint64_t dst = static_cast<uint64_t>(slot_ids[t]) * kv_slot_elems +
			     static_cast<uint64_t>(positions[t]) * static_cast<uint64_t>(stride) +
			     static_cast<uint64_t>(rem);
	k_cache[dst] = f32_to_f16_bits(k_in[gid]);
	v_cache[dst] = f32_to_f16_bits(v_in[gid]);
}

/* -------------------------------------------------------------------------- */
/* 5. gqa_attention: causal GQA over FP16 KV cache + optional sigmoid(gate)   */
/*    Grid: (n_heads, n_tokens, 1), Block: (128, 1, 1) (4 wave32 warps)       */
/*    Dynamic shared memory: 4 * head_dim * sizeof(float)                     */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void gqa_attention_head(const float    *q,
						   const uint16_t *k_cache_slot,
						   const uint16_t *v_cache_slot,
						   const float    *gate,
						   float          *out,
						   float          *sh_o,
						   float          *sh_m,
						   float          *sh_l,
						   uint32_t        h,
						   uint32_t        t,
						   uint32_t        seq_len,
						   uint32_t        n_heads,
						   uint32_t        n_kv_heads,
						   uint32_t        head_dim,
						   uint32_t        has_output_gate,
						   float           scale)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	const uint32_t hd        = head_dim;
	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
	const uint64_t kv_stride = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(hd);
	const uint64_t kvh_off   = static_cast<uint64_t>(kvh) * static_cast<uint64_t>(hd);
	const float   *qh        = q + q_base;

	float *my_o = sh_o + warp * hd;
	for (uint32_t i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	for (uint32_t s = warp; s < seq_len; s += n_warps) {
		const uint16_t *ks = k_cache_slot + static_cast<uint64_t>(s) * kv_stride + kvh_off;
		const uint16_t *vs = v_cache_slot + static_cast<uint64_t>(s) * kv_stride + kvh_off;

		float dot = 0.0f;
		for (uint32_t i = lane; i < hd; i += 32u)
			dot = fmaf(qh[i], f16_bits_to_f32(ks[i]), dot);
		const float sc = wave32_sum_all(dot) * scale;

		const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
		const float w     = expf(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint32_t i = lane; i < hd; i += 32u)
			my_o[i] = fmaf(w, f16_bits_to_f32(vs[i]), my_o[i] * alpha);
	}

	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint32_t i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention(const float    *q,
					 const uint16_t *k_cache,
					 const uint16_t *v_cache,
					 const float    *gate,
					 float          *out,
					 uint32_t        n_tokens,
					 uint32_t        n_heads,
					 uint32_t        n_kv_heads,
					 uint32_t        head_dim,
					 uint32_t        pos,
					 uint32_t        has_output_gate,
					 float           scale)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_tokens)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[8];
	__shared__ float sh_l[8];

	gqa_attention_head(q, k_cache, v_cache, gate, out, sh_o, sh_m, sh_l,
			   h, t, pos + t + 1u, n_heads, n_kv_heads, head_dim,
			   has_output_gate, scale);
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_batched(const float    *q,
						 const uint16_t *k_cache,
						 const uint16_t *v_cache,
						 const float    *gate,
						 float          *out,
						 const uint32_t *slot_ids,
						 const uint32_t *positions,
						 uint64_t        kv_slot_elems,
						 uint32_t        n_items,
						 uint32_t        n_heads,
						 uint32_t        n_kv_heads,
						 uint32_t        head_dim,
						 uint32_t        has_output_gate,
						 float           scale)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[8];
	__shared__ float sh_l[8];

	const uint64_t slot_base = static_cast<uint64_t>(slot_ids[t]) * kv_slot_elems;
	gqa_attention_head(q, k_cache + slot_base, v_cache + slot_base, gate, out,
			   sh_o, sh_m, sh_l, h, t, positions[t] + 1u,
			   n_heads, n_kv_heads, head_dim, has_output_gate, scale);
}

/* -------------------------------------------------------------------------- */
/* 5b. Stage 2b.4 Paged KV Write, Paged GQA & Adaptive Split-K FlashDecoding  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void kv_cache_write_paged(
	const float    *k_in,
	const float    *v_in,
	uint8_t        *k_pool,
	uint8_t        *v_pool,
	const uint32_t *block_tables,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_tokens,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        is_batched,
	uint32_t        use_group32)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
			     static_cast<uint64_t>(threadIdx.x);

	if (use_group32 != 0u) {
		const uint32_t n_groups = head_dim >> 5;
		const uint64_t stride_g = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(n_groups);
		const uint64_t total    = static_cast<uint64_t>(n_tokens) * stride_g;
		if (gid >= total)
			return;

		const uint32_t tok = static_cast<uint32_t>(gid / stride_g);
		const uint32_t rem = static_cast<uint32_t>(gid % stride_g);
		const uint32_t kvh = rem / n_groups;
		const uint32_t grp = rem % n_groups;

		const uint32_t sid  = (is_batched != 0u) ? slot_ids[tok] : slot_id;
		const uint32_t pos  = (is_batched != 0u) ? positions[tok] : (pos_base + tok);
		const uint32_t phys = block_tables[static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot) +
						   static_cast<uint64_t>(pos >> KV_BLOCK_SHIFT)];
		const uint32_t off_in_blk = pos & (KV_BLOCK_SIZE - 1u);

		const uint64_t src_off = (static_cast<uint64_t>(tok) * static_cast<uint64_t>(n_kv_heads) +
					  static_cast<uint64_t>(kvh)) * static_cast<uint64_t>(head_dim) +
					 static_cast<uint64_t>(grp) * 32ull;
		const uint64_t k_grp_bytes = (kv_type_k == KV_TYPE_F16) ? 64ull
					     : ((kv_type_k == KV_TYPE_Q8_0) ? 34ull : 18ull);
		const uint64_t v_grp_bytes = (kv_type_v == KV_TYPE_F16) ? 64ull
					     : ((kv_type_v == KV_TYPE_Q8_0) ? 34ull : 18ull);

		const uint64_t k_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes) +
				       static_cast<uint64_t>(grp) * k_grp_bytes;
		const uint64_t v_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes) +
				       static_cast<uint64_t>(grp) * v_grp_bytes;

		kv_pack_group32(kv_type_k, k_in + src_off, k_pool + k_dst);
		kv_pack_group32(kv_type_v, v_in + src_off, v_pool + v_dst);
		return;
	}

	/* F16-only element-per-thread fallback when head_dim % 32 != 0 */
	const uint64_t stride = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(head_dim);
	const uint64_t total  = static_cast<uint64_t>(n_tokens) * stride;
	if (gid >= total)
		return;

	const uint32_t tok = static_cast<uint32_t>(gid / stride);
	const uint32_t rem = static_cast<uint32_t>(gid % stride);
	const uint32_t kvh = rem / head_dim;
	const uint32_t d   = rem % head_dim;

	const uint32_t sid  = (is_batched != 0u) ? slot_ids[tok] : slot_id;
	const uint32_t pos  = (is_batched != 0u) ? positions[tok] : (pos_base + tok);
	const uint32_t phys = block_tables[static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot) +
					   static_cast<uint64_t>(pos >> KV_BLOCK_SHIFT)];
	const uint32_t off_in_blk = pos & (KV_BLOCK_SIZE - 1u);

	const uint64_t k_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes) +
			       static_cast<uint64_t>(d) * 2ull;
	const uint64_t v_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes) +
			       static_cast<uint64_t>(d) * 2ull;
	write_u16_le(k_pool + k_dst, f32_to_f16_bits(k_in[gid]));
	write_u16_le(v_pool + v_dst, f32_to_f16_bits(v_in[gid]));
}

/* Shared block-range online-softmax core across 4 Wave32 warps (blockDim.x == 128).
 * Resolves phys_blk once per 16-token logical block and reduces partial (m, l, O)
 * across the 4 waves in LDS (4 * hd + 16 floats). */
__device__ __forceinline__ void gqa_paged_block_range(const float    *qh,
						      const uint8_t  *k_pool,
						      const uint8_t  *v_pool,
						      const uint32_t *slot_bt,
						      float          *sh_o,
						      float          *sh_m,
						      float          *sh_l,
						      uint32_t        kvh,
						      uint32_t        n_kv_heads,
						      uint32_t        head_dim,
						      uint32_t        seq_len,
						      uint32_t        b0,
						      uint32_t        b1,
						      uint32_t        kv_type_k,
						      uint32_t        kv_type_v,
						      uint32_t        k_row_bytes,
						      uint32_t        v_row_bytes,
						      float           scale,
						      bool           &have_m_out,
						      float          &m_global_out,
						      float          &l_global_out,
						      float           sg_scale_out[4])
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	float *my_o = sh_o + warp * head_dim;
	for (uint32_t i = lane; i < head_dim; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = -INFINITY;
	float l_sg = 0.0f;

	const uint64_t k_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(k_row_bytes);
	const uint64_t v_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(v_row_bytes);

	for (uint32_t b = b0; b < b1; b++) {
		const uint32_t phys     = slot_bt[b];
		const uint32_t tok_base = b << KV_BLOCK_SHIFT;
		const uint32_t rem      = seq_len - tok_base;
		const uint32_t blk_len  = (rem < KV_BLOCK_SIZE) ? rem : KV_BLOCK_SIZE;

		const uint64_t kvh_blk  = static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_kv_heads) +
					  static_cast<uint64_t>(kvh);
		const uint8_t *k_blk    = k_pool + kvh_blk * k_blk_stride;
		const uint8_t *v_blk    = v_pool + kvh_blk * v_blk_stride;

		for (uint32_t off = warp; off < blk_len; off += n_warps) {
			const uint8_t *ks = k_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(k_row_bytes);
			const uint8_t *vs = v_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(v_row_bytes);

			float dot = 0.0f;
			for (uint32_t i = lane; i < head_dim; i += 32u)
				dot = fmaf(qh[i], kv_load_elem(kv_type_k, ks, i), dot);
			const float sc = warp_sum_32(dot) * scale;

			const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
			const float w     = expf(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			for (uint32_t i = lane; i < head_dim; i += 32u)
				my_o[i] = fmaf(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
		}
	}

	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	for (uint32_t k = 0u; k < 4u; k++) {
		if (k < n_warps && sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale_out[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale_out[k] = 0.0f;
		}
	}

	have_m_out   = have_m;
	m_global_out = m_global;
	l_global_out = l_global;
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	const float    *gate,
	float          *out,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        has_output_gate,
	uint32_t        is_batched,
	float           scale)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[8];
	__shared__ float sh_l[8];

	const uint32_t tid        = threadIdx.x;
	const uint32_t tg_size    = blockDim.x;
	const uint32_t n_warps    = tg_size >> 5;
	const uint32_t gqa_ratio  = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh        = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
	const uint32_t sid        = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t seq_len    = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);
	const uint32_t total_blks = (seq_len + KV_BLOCK_SIZE - 1u) >> KV_BLOCK_SHIFT;

	const uint64_t q_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				 static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
	const uint32_t *slot_bt = block_tables +
				  static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot);

	bool  have_m   = false;
	float m_global = -INFINITY;
	float l_global = 0.0f;
	float sg_scale[4];

	gqa_paged_block_range(q + q_base, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
			      kvh, n_kv_heads, head_dim, seq_len, 0u, total_blks,
			      kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale,
			      have_m, m_global, l_global, sg_scale);

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	for (uint32_t i = tid; i < head_dim; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * head_dim + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_splitk(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	float          *splitk_o,
	float          *splitk_ml,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        is_batched,
	uint32_t        n_splits,
	float           scale)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_items || split >= n_splits)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t n_warps = tg_size >> 5;
	const uint32_t sid     = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);

	const uint32_t total_blks     = (seq_len + KV_BLOCK_SIZE - 1u) >> KV_BLOCK_SHIFT;
	const uint32_t blks_per_split = (total_blks + n_splits - 1u) / n_splits;
	const uint32_t b0             = split * blks_per_split;
	const uint32_t b1             = (b0 + blks_per_split < total_blks) ? (b0 + blks_per_split) : total_blks;

	const uint64_t ml_idx = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				 static_cast<uint64_t>(h)) * static_cast<uint64_t>(n_splits) +
				static_cast<uint64_t>(split);

	if (b0 >= total_blks) {
		if (tid == 0u) {
			splitk_ml[ml_idx * 2ull]       = -INFINITY;
			splitk_ml[ml_idx * 2ull + 1ull] = 0.0f;
		}
		return;
	}

	extern __shared__ float sh_o[];
	__shared__ float sh_m[8];
	__shared__ float sh_l[8];

	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
	const uint32_t *slot_bt  = block_tables +
				   static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot);

	bool  have_m   = false;
	float m_global = -INFINITY;
	float l_global = 0.0f;
	float sg_scale[4];

	gqa_paged_block_range(q + q_base, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
			      kvh, n_kv_heads, head_dim, seq_len, b0, b1,
			      kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale,
			      have_m, m_global, l_global, sg_scale);

	if (tid == 0u) {
		splitk_ml[ml_idx * 2ull]        = have_m ? m_global : -INFINITY;
		splitk_ml[ml_idx * 2ull + 1ull] = l_global;
	}

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	float *o_dst = splitk_o + ml_idx * static_cast<uint64_t>(head_dim);
	for (uint32_t i = tid; i < head_dim; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * head_dim + i], sg_scale[k], acc);
		o_dst[i] = acc * inv_l;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_splitk_reduce(
	const float *splitk_o,
	const float *splitk_ml,
	const float *gate,
	float       *out,
	uint32_t     n_items,
	uint32_t     n_heads,
	uint32_t     head_dim,
	uint32_t     n_splits,
	uint32_t     has_output_gate)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t ns      = (n_splits <= 32u) ? n_splits : 32u;

	__shared__ float sh_m[32];
	__shared__ float sh_l[32];
	__shared__ float sh_w[32];

	const uint64_t ml_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				  static_cast<uint64_t>(h)) * static_cast<uint64_t>(n_splits);

	if (tid < ns) {
		sh_m[tid] = splitk_ml[(ml_base + static_cast<uint64_t>(tid)) * 2ull];
		sh_l[tid] = splitk_ml[(ml_base + static_cast<uint64_t>(tid)) * 2ull + 1ull];
	}
	__syncthreads();

	if (tid == 0u) {
		bool  have_m   = false;
		float m_global = -INFINITY;
		for (uint32_t s = 0u; s < ns; s++) {
			if (sh_l[s] > 0.0f) {
				m_global = have_m ? fmaxf(m_global, sh_m[s]) : sh_m[s];
				have_m = true;
			}
		}
		float l_sum = 0.0f;
		for (uint32_t s = 0u; s < ns; s++) {
			if (sh_l[s] > 0.0f) {
				const float w = sh_l[s] * expf(sh_m[s] - m_global);
				sh_w[s] = w;
				l_sum += w;
			} else {
				sh_w[s] = 0.0f;
			}
		}
		sh_l[0] = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
	}
	__syncthreads();

	const float inv_l = sh_l[0];
	const uint64_t q_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				 static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);

	for (uint32_t d = tid; d < head_dim; d += tg_size) {
		float acc = 0.0f;
		for (uint32_t s = 0u; s < ns; s++) {
			const float w = sh_w[s];
			if (w > 0.0f) {
				const uint64_t o_idx = (ml_base + static_cast<uint64_t>(s)) *
						       static_cast<uint64_t>(head_dim) +
						       static_cast<uint64_t>(d);
				acc = fmaf(splitk_o[o_idx], w, acc);
			}
		}
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + d]);
		out[q_base + d] = val;
	}
}

/* -------------------------------------------------------------------------- */
/* 6 & 7. Elementwise helpers: swiglu_mul, add_residual, zero_f32, concat_2d  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void swiglu_mul(const float *gate,
				      const float *up,
				      float       *out,
				      uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	out[gid] = silu_f32(gate[gid]) * up[gid];
}

extern "C" __global__ __launch_bounds__(256) void add_residual(float       *h,
					const float *x,
					uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	h[gid] += x[gid];
}

extern "C" __global__ __launch_bounds__(256) void zero_f32(float   *dst,
				    uint32_t count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[gid] = 0.0f;
}

extern "C" __global__ __launch_bounds__(256) void concat_2d(const float *a,
				     const float *b,
				     float       *out,
				     uint32_t     n_tokens,
				     uint32_t     dim_a,
				     uint32_t     dim_b)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t row_w = dim_a + dim_b;
	const uint32_t total = n_tokens * row_w;
	if (gid >= total)
		return;
	const uint32_t t = gid / row_w;
	const uint32_t c = gid % row_w;
	if (c < dim_a)
		out[gid] = a[static_cast<uint64_t>(t) * static_cast<uint64_t>(dim_a) + static_cast<uint64_t>(c)];
	else
		out[gid] = b[static_cast<uint64_t>(t) * static_cast<uint64_t>(dim_b) + static_cast<uint64_t>(c - dim_a)];
}

/* -------------------------------------------------------------------------- */
/* 8. Gated DeltaNet: Conv1d + Recurrence + History                           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void deltanet_conv1d_silu(const float *qkv_in,
						const float *conv_w,
						float       *conv_state,
						float       *qkv_out,
						float       *hist_conv,
						uint32_t     n_tokens,
						uint32_t     qkv_dim,
						uint32_t     conv_k,
						uint32_t     record_history,
						uint32_t     max_hist_slots,
						uint32_t     hist_slot_offset)
{
	const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= qkv_dim)
		return;

	const uint32_t conv_hist   = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const uint64_t slot_stride = static_cast<uint64_t>(qkv_dim) * static_cast<uint64_t>(conv_hist);
	const float   *wc          = conv_w + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_k);

	if (conv_k == 4u) {
		float *cs = conv_state + static_cast<uint64_t>(c) * 3ull;
		float s0 = cs[0];
		float s1 = cs[1];
		float s2 = cs[2];
		const float w0 = wc[0];
		const float w1 = wc[1];
		const float w2 = wc[2];
		const float w3 = wc[3];

		for (uint32_t t = 0u; t < n_tokens; t++) {
			const uint64_t idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim) +
					     static_cast<uint64_t>(c);
			const float x_cur = qkv_in[idx];
			const float acc = fmaf(x_cur, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)));
			s0 = s1;
			s1 = s2;
			s2 = x_cur;
			qkv_out[idx] = silu_f32(acc);
			const uint32_t slot = hist_slot_offset + t;
			if (record_history != 0u && slot < max_hist_slots) {
				float *hs = hist_conv + static_cast<uint64_t>(slot) * slot_stride +
					    static_cast<uint64_t>(c) * 3ull;
				hs[0] = s0;
				hs[1] = s1;
				hs[2] = s2;
			}
		}
		cs[0] = s0;
		cs[1] = s1;
		cs[2] = s2;
		return;
	}

	float *cs = conv_state + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_hist);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint64_t idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim) +
				     static_cast<uint64_t>(c);
		const float x_cur = qkv_in[idx];
		float acc = 0.0f;
		if (conv_hist > 0u) {
			for (uint32_t m = 0u; m < conv_hist; m++)
				acc = fmaf(cs[m], wc[m], acc);
			acc = fmaf(x_cur, wc[conv_hist], acc);
			for (uint32_t m = 0u; m + 1u < conv_hist; m++)
				cs[m] = cs[m + 1u];
			cs[conv_hist - 1u] = x_cur;
			const uint32_t slot = hist_slot_offset + t;
			if (record_history != 0u && slot < max_hist_slots) {
				float *hs = hist_conv + static_cast<uint64_t>(slot) * slot_stride +
					    static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_hist);
				for (uint32_t m = 0u; m < conv_hist; m++)
					hs[m] = cs[m];
			}
		} else {
			acc = x_cur * wc[0];
		}
		qkv_out[idx] = silu_f32(acc);
	}
}

extern "C" __global__ __launch_bounds__(256) void deltanet_conv1d_silu_batched(const float    *qkv_in,
							const float    *conv_w,
							float          *conv_state,
							float          *qkv_out,
							const uint32_t *slot_ids,
							uint32_t        n_items,
							uint32_t        qkv_dim,
							uint32_t        conv_k)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_items * qkv_dim;
	if (gid >= total)
		return;

	const uint32_t t         = gid / qkv_dim;
	const uint32_t c         = gid % qkv_dim;
	const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const uint64_t slot_off  = static_cast<uint64_t>(slot_ids[t]) *
				   static_cast<uint64_t>(qkv_dim) * static_cast<uint64_t>(conv_hist);
	const float   *wc        = conv_w + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_k);
	const float    x_cur     = qkv_in[gid];

	if (conv_k == 4u) {
		float *cs = conv_state + slot_off + static_cast<uint64_t>(c) * 3ull;
		const float s0 = cs[0];
		const float s1 = cs[1];
		const float s2 = cs[2];
		const float acc = fmaf(x_cur, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], s0 * wc[0])));
		cs[0] = s1;
		cs[1] = s2;
		cs[2] = x_cur;
		qkv_out[gid] = silu_f32(acc);
		return;
	}

	float acc = 0.0f;
	if (conv_hist > 0u) {
		float *cs = conv_state + slot_off + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_hist);
		for (uint32_t m = 0u; m < conv_hist; m++)
			acc = fmaf(cs[m], wc[m], acc);
		acc = fmaf(x_cur, wc[conv_hist], acc);
		for (uint32_t m = 0u; m + 1u < conv_hist; m++)
			cs[m] = cs[m + 1u];
		cs[conv_hist - 1u] = x_cur;
	} else {
		acc = x_cur * wc[0];
	}
	qkv_out[gid] = silu_f32(acc);
}

template <bool kSupportHistory>
__device__ __forceinline__ void deltanet_recurrence_norm_step(const float *qkv_conv,
							      const float *z_all,
							      const float *a_all,
							      const float *b_all,
							      const float *ssm_dt_bias,
							      const float *ssm_a,
							      const float *ssm_norm_w,
							      float       *delta_s_head,
							      float       *y_out,
							      float       *hist_s_head,
							      float       *q_sh,
							      float       *k_sh,
							      float       *y_sh,
							      float       *sh_red0,
							      float       *sh_red1,
							      uint32_t     t,
							      uint32_t     vh,
							      uint32_t     kh,
							      uint32_t     qkv_dim,
							      uint32_t     inner_dim,
							      uint32_t     qk_total,
							      uint32_t     v_heads,
							      uint32_t     k_dim,
							      uint32_t     v_dim,
							      float        q_scale,
							      float        rms_eps,
							      uint32_t     gate_sigmoid,
							      bool         rec)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;
	const uint32_t k_dim4  = k_dim & ~3u;

	const float *qkv_t = qkv_conv + static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim);
	const float *qh_in = qkv_t + static_cast<uint64_t>(kh) * static_cast<uint64_t>(k_dim);
	const float *kh_in = qkv_t + static_cast<uint64_t>(qk_total) +
			     static_cast<uint64_t>(kh) * static_cast<uint64_t>(k_dim);
	const float *vh_in = qkv_t + static_cast<uint64_t>(2u * qk_total) +
			     static_cast<uint64_t>(vh) * static_cast<uint64_t>(v_dim);

	/* 1. Cooperatively load and L2-normalize Q[kh] and K[kh] */
	float q_ss = 0.0f;
	float k_ss = 0.0f;
	for (uint32_t i = tid; i < k_dim; i += tg_size) {
		const float qv = qh_in[i];
		const float kv = kh_in[i];
		q_sh[i] = qv;
		k_sh[i] = kv;
		q_ss = fmaf(qv, qv, q_ss);
		k_ss = fmaf(kv, kv, k_ss);
	}
	q_ss = wave32_sum(q_ss);
	k_ss = wave32_sum(k_ss);
	if (lane == 0u) {
		sh_red0[warp] = q_ss;
		sh_red1[warp] = k_ss;
	}
	__syncthreads();

	if (warp == 0u) {
		float vq = (lane < n_warps) ? sh_red0[lane] : 0.0f;
		float vk = (lane < n_warps) ? sh_red1[lane] : 0.0f;
		vq = wave32_sum(vq);
		vk = wave32_sum(vk);
		if (lane == 0u) {
			sh_red0[0] = q_scale * rsqrtf(vq + 1e-6f);
			sh_red1[0] = rsqrtf(vk + 1e-6f);
		}
	}
	__syncthreads();

	const float q_inv = sh_red0[0];
	const float k_inv = sh_red1[0];
	for (uint32_t i = tid; i < k_dim; i += tg_size) {
		q_sh[i] *= q_inv;
		k_sh[i] *= k_inv;
	}
	__syncthreads();

	/* 2. Per-head decay and beta scalars */
	const float a_in  = a_all[static_cast<uint64_t>(t) * static_cast<uint64_t>(v_heads) +
				  static_cast<uint64_t>(vh)] + ssm_dt_bias[vh];
	const float sp    = softplus_f32(a_in);
	const float decay = expf(ssm_a[vh] * sp);
	const float beta  = sigmoid_f32(b_all[static_cast<uint64_t>(t) * static_cast<uint64_t>(v_heads) +
					      static_cast<uint64_t>(vh)]);

	/* 3. State decay, prediction, rank-1 delta update, Q readout, optional history ring */
	float y_ss = 0.0f;
	const uint64_t vd = static_cast<uint64_t>(v_dim);
	for (uint32_t j = tid; j < v_dim; j += tg_size) {
		float *scol = delta_s_head + static_cast<uint64_t>(j);
		float pred_raw = 0.0f;
		uint32_t i = 0u;
		for (; i < k_dim4; i += 4u) {
			pred_raw = fmaf(scol[static_cast<uint64_t>(i + 0u) * vd], k_sh[i + 0u], pred_raw);
			pred_raw = fmaf(scol[static_cast<uint64_t>(i + 1u) * vd], k_sh[i + 1u], pred_raw);
			pred_raw = fmaf(scol[static_cast<uint64_t>(i + 2u) * vd], k_sh[i + 2u], pred_raw);
			pred_raw = fmaf(scol[static_cast<uint64_t>(i + 3u) * vd], k_sh[i + 3u], pred_raw);
		}
		for (; i < k_dim; i++)
			pred_raw = fmaf(scol[static_cast<uint64_t>(i) * vd], k_sh[i], pred_raw);

		const float pred  = pred_raw * decay;
		const float delta = beta * (vh_in[j] - pred);
		float y_val = 0.0f;
		float *hcol = (kSupportHistory && rec) ? (hist_s_head + static_cast<uint64_t>(j)) : scol;

		i = 0u;
		for (; i < k_dim4; i += 4u) {
			const uint64_t o0 = static_cast<uint64_t>(i + 0u) * vd;
			const uint64_t o1 = static_cast<uint64_t>(i + 1u) * vd;
			const uint64_t o2 = static_cast<uint64_t>(i + 2u) * vd;
			const uint64_t o3 = static_cast<uint64_t>(i + 3u) * vd;
			const float sn0 = fmaf(scol[o0], decay, k_sh[i + 0u] * delta);
			const float sn1 = fmaf(scol[o1], decay, k_sh[i + 1u] * delta);
			const float sn2 = fmaf(scol[o2], decay, k_sh[i + 2u] * delta);
			const float sn3 = fmaf(scol[o3], decay, k_sh[i + 3u] * delta);
			scol[o0] = sn0; scol[o1] = sn1; scol[o2] = sn2; scol[o3] = sn3;
			if (kSupportHistory && rec) {
				hcol[o0] = sn0; hcol[o1] = sn1; hcol[o2] = sn2; hcol[o3] = sn3;
			}
			y_val = fmaf(sn0, q_sh[i + 0u], y_val);
			y_val = fmaf(sn1, q_sh[i + 1u], y_val);
			y_val = fmaf(sn2, q_sh[i + 2u], y_val);
			y_val = fmaf(sn3, q_sh[i + 3u], y_val);
		}
		for (; i < k_dim; i++) {
			const uint64_t oi = static_cast<uint64_t>(i) * vd;
			const float sn = fmaf(scol[oi], decay, k_sh[i] * delta);
			scol[oi] = sn;
			if (kSupportHistory && rec)
				hcol[oi] = sn;
			y_val = fmaf(sn, q_sh[i], y_val);
		}
		y_sh[j] = y_val;
		y_ss = fmaf(y_val, y_val, y_ss);
	}

	/* 4. Per-head RMSNorm with ssm_norm_w and SiLU(z) or Sigmoid(z) gating */
	y_ss = wave32_sum(y_ss);
	if (lane == 0u)
		sh_red0[warp] = y_ss;
	__syncthreads();

	if (warp == 0u) {
		float vy = (lane < n_warps) ? sh_red0[lane] : 0.0f;
		vy = wave32_sum(vy);
		if (lane == 0u)
			sh_red0[0] = rsqrtf(vy / static_cast<float>(v_dim) + rms_eps);
	}
	__syncthreads();

	const float y_inv = sh_red0[0];
	const uint64_t out_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(inner_dim) +
				  static_cast<uint64_t>(vh) * static_cast<uint64_t>(v_dim);
	for (uint32_t j = tid; j < v_dim; j += tg_size) {
		const float z_val = z_all[out_base + j];
		const float g_val = (gate_sigmoid != 0u) ? sigmoid_f32(z_val) : silu_f32(z_val);
		y_out[out_base + j] = y_sh[j] * y_inv * ssm_norm_w[j] * g_val;
	}
}

extern "C" __global__ __launch_bounds__(128) void deltanet_recurrence_norm(const float *qkv_conv,
						    const float *z_all,
						    const float *a_all,
						    const float *b_all,
						    const float *ssm_dt_bias,
						    const float *ssm_a,
						    const float *ssm_norm_w,
						    float       *delta_s,
						    float       *y_out,
						    float       *hist_s,
						    uint32_t     n_tokens,
						    uint32_t     qkv_dim,
						    uint32_t     inner_dim,
						    uint32_t     k_heads,
						    uint32_t     v_heads,
						    uint32_t     k_dim,
						    uint32_t     v_dim,
						    float        rms_eps,
						    uint32_t     gate_sigmoid,
						    uint32_t     record_history,
						    uint32_t     max_hist_slots,
						    uint32_t     hist_slot_offset)
{
	const uint32_t vh = blockIdx.x;
	if (vh >= v_heads)
		return;

	extern __shared__ float sh_mem[];
	float *q_sh = sh_mem;
	float *k_sh = sh_mem + k_dim;
	float *y_sh = sh_mem + 2u * k_dim;

	__shared__ float sh_red0[32];
	__shared__ float sh_red1[32];

	const uint32_t qk_total    = k_heads * k_dim;
	const uint32_t kh          = (k_heads > 0u) ? (vh % k_heads) : 0u;
	const float    q_scale     = rsqrtf(static_cast<float>(k_dim));
	const uint64_t head_s_size = static_cast<uint64_t>(k_dim) * static_cast<uint64_t>(v_dim);
	const uint64_t s_base      = static_cast<uint64_t>(vh) * head_s_size;
	const uint64_t slot_s_size = static_cast<uint64_t>(v_heads) * head_s_size;

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t slot = hist_slot_offset + t;
		const bool rec = (record_history != 0u && slot < max_hist_slots);
		float *hist_s_head = rec ? (hist_s + static_cast<uint64_t>(slot) * slot_s_size + s_base)
					 : nullptr;

		deltanet_recurrence_norm_step<true>(
			qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
			delta_s + s_base, y_out, hist_s_head, q_sh, k_sh, y_sh, sh_red0, sh_red1,
			t, vh, kh, qkv_dim, inner_dim, qk_total, v_heads, k_dim, v_dim,
			q_scale, rms_eps, gate_sigmoid, rec);
		__syncthreads();
	}
}

extern "C" __global__ __launch_bounds__(128) void deltanet_recurrence_norm_batched(const float    *qkv_conv,
							    const float    *z_all,
							    const float    *a_all,
							    const float    *b_all,
							    const float    *ssm_dt_bias,
							    const float    *ssm_a,
							    const float    *ssm_norm_w,
							    float          *delta_s,
							    float          *y_out,
							    const uint32_t *slot_ids,
							    uint32_t        n_items,
							    uint32_t        qkv_dim,
							    uint32_t        inner_dim,
							    uint32_t        k_heads,
							    uint32_t        v_heads,
							    uint32_t        k_dim,
							    uint32_t        v_dim,
							    float           rms_eps,
							    uint32_t        gate_sigmoid)
{
	const uint32_t vh = blockIdx.x;
	const uint32_t t  = blockIdx.y;
	if (vh >= v_heads || t >= n_items)
		return;

	extern __shared__ float sh_mem[];
	float *q_sh = sh_mem;
	float *k_sh = sh_mem + k_dim;
	float *y_sh = sh_mem + 2u * k_dim;

	__shared__ float sh_red0[32];
	__shared__ float sh_red1[32];

	const uint32_t qk_total    = k_heads * k_dim;
	const uint32_t kh          = (k_heads > 0u) ? (vh % k_heads) : 0u;
	const float    q_scale     = rsqrtf(static_cast<float>(k_dim));
	const uint64_t head_s_size = static_cast<uint64_t>(k_dim) * static_cast<uint64_t>(v_dim);
	const uint64_t slot_s_size = static_cast<uint64_t>(v_heads) * head_s_size;
	const uint64_t s_base      = static_cast<uint64_t>(slot_ids[t]) * slot_s_size +
				     static_cast<uint64_t>(vh) * head_s_size;

	deltanet_recurrence_norm_step<false>(
		qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
		delta_s + s_base, y_out, nullptr, q_sh, k_sh, y_sh, sh_red0, sh_red1,
		t, vh, kh, qkv_dim, inner_dim, qk_total, v_heads, k_dim, v_dim,
		q_scale, rms_eps, gate_sigmoid, false);
}

/* -------------------------------------------------------------------------- */
/* 9. Zero-copy wire conversion directly against shared Stage 2a r9700_gpuva  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void pack_fp32_to_fp16(const float *src,
					     uint16_t    *dst,
					     uint64_t     half_offset,
					     uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[half_offset + static_cast<uint64_t>(gid)] = f32_to_f16_bits(src[gid]);
}

extern "C" __global__ __launch_bounds__(256) void unpack_fp16_to_fp32(const uint16_t *src,
					       float          *dst,
					       uint64_t        half_offset,
					       uint32_t        count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[gid] = f16_bits_to_f32(src[half_offset + static_cast<uint64_t>(gid)]);
}

extern "C" __global__ __launch_bounds__(256) void add_fp16_to_fp32(const uint16_t *src,
					    float          *dst,
					    uint64_t        half_offset,
					    uint32_t        count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[gid] += f16_bits_to_f32(src[half_offset + static_cast<uint64_t>(gid)]);
}

/* -------------------------------------------------------------------------- */
/* 10. MoE Kernels (qwen35moe & qwen4exp + heterogeneous expert-split)        */
/* -------------------------------------------------------------------------- */

/*
 * moe_router_topk:
 *   Grid: (n_tokens, 1, 1), Block: (128, 1, 1) (4 wave32 warps)
 *   Dynamic shared memory: n_experts * sizeof(float)
 */
extern "C" __global__ __launch_bounds__(128) void moe_router_topk(const float *logits,
					   int32_t     *expert_ids,
					   float       *expert_weights,
					   uint32_t     n_tokens,
					   uint32_t     n_experts,
					   uint32_t     top_k,
					   uint32_t     norm_weights,
					   float        weights_scale)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (t >= n_tokens)
		return;

	extern __shared__ float sh_probs[];
	__shared__ float sh_red[32];
	__shared__ float sh_red2[32];

	const float *row = logits + static_cast<uint64_t>(t) * static_cast<uint64_t>(n_experts);

	/* 1. Parallel max */
	float lmax = -INFINITY;
	for (uint32_t e = tid; e < n_experts; e += tg_size)
		lmax = fmaxf(lmax, row[e]);
	lmax = wave32_max(lmax);
	if (lane == 0u)
		sh_red[warp] = lmax;
	__syncthreads();

	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red[lane] : -INFINITY;
		v = wave32_max(v);
		if (lane == 0u)
			sh_red[0] = v;
	}
	__syncthreads();
	const float max_v = sh_red[0];

	/* 2. Parallel exp + sum */
	float lsum = 0.0f;
	for (uint32_t e = tid; e < n_experts; e += tg_size) {
		const float ev = expf(row[e] - max_v);
		sh_probs[e] = ev;
		lsum += ev;
	}
	lsum = wave32_sum(lsum);
	if (lane == 0u)
		sh_red2[warp] = lsum;
	__syncthreads();

	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red2[lane] : 0.0f;
		v = wave32_sum(v);
		if (lane == 0u)
			sh_red2[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
	}
	__syncthreads();
	const float inv_sum = sh_red2[0];

	for (uint32_t e = tid; e < n_experts; e += tg_size)
		sh_probs[e] *= inv_sum;
	__syncthreads();

	/* 3. Deterministic top-K selection (tie-break: smaller expert index) */
	if (warp == 0u) {
		const uint64_t out_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k);
		float w_sum = 0.0f;

		for (uint32_t k = 0u; k < top_k; k++) {
			float    best_v = -INFINITY;
			uint32_t best_e = 0xFFFFFFFFu;
			for (uint32_t e = lane; e < n_experts; e += 32u) {
				const float pv = sh_probs[e];
				if (pv > best_v || (pv == best_v && e < best_e)) {
					best_v = pv;
					best_e = e;
				}
			}
			for (uint32_t delta = 16u; delta > 0u; delta >>= 1) {
				const float    ov = __shfl_down(best_v, delta, 32);
				const uint32_t oe = __shfl_down(best_e, delta, 32);
				if (ov > best_v || (ov == best_v && oe < best_e)) {
					best_v = ov;
					best_e = oe;
				}
			}
			if (lane == 0u) {
				if (best_e < n_experts) {
					sh_probs[best_e] = -INFINITY;
					expert_ids[out_base + k] = static_cast<int32_t>(best_e);
					expert_weights[out_base + k] = best_v;
					w_sum += best_v;
				} else {
					expert_ids[out_base + k] = 0;
					expert_weights[out_base + k] = 0.0f;
				}
			}
			__threadfence_block();
		}

		if (lane == 0u) {
			const float scale = (norm_weights != 0u && w_sum > 0.0f)
					    ? (weights_scale / w_sum)
					    : weights_scale;
			for (uint32_t k = 0u; k < top_k; k++)
				expert_weights[out_base + k] *= scale;
		}
	}
}

/*
 * moe_gate_up_swiglu_<quant>:
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_gate_up_swiglu_impl(const float   *X,
							const uint8_t *gate_w,
							const uint8_t *up_w,
							const int32_t *expert_ids,
							float         *moe_act,
							uint32_t       n_tokens,
							uint32_t       d_model,
							uint32_t       d_ff_exp,
							uint32_t       top_k,
							uint32_t       exp_start,
							uint32_t       exp_end,
							uint32_t       gate_row_bytes,
							uint32_t       up_row_bytes,
							uint64_t       gate_exp_stride,
							uint64_t       up_exp_stride,
							uint64_t       up_base_offset)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_w + static_cast<uint64_t>(le) * gate_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(gate_row_bytes);
	const uint8_t *urow = up_w + up_base_offset + static_cast<uint64_t>(le) * up_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(up_row_bytes);

	const float g = dot_quant_row_wave32<QTYPE>(xt, grow, d_model, lane);
	const float u = dot_quant_row_wave32<QTYPE>(xt, urow, d_model, lane);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] =
			silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_HIP(NAME, QTYPE)                                         \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
				const uint8_t *gate_w,                              \
				const uint8_t *up_w,                                \
				const int32_t *expert_ids,                          \
				float         *moe_act,                             \
				uint32_t       n_tokens,                            \
				uint32_t       d_model,                             \
				uint32_t       d_ff_exp,                            \
				uint32_t       top_k,                               \
				uint32_t       exp_start,                           \
				uint32_t       exp_end,                             \
				uint32_t       gate_row_bytes,                      \
				uint32_t       up_row_bytes,                        \
				uint64_t       gate_exp_stride,                     \
				uint64_t       up_exp_stride,                       \
				uint64_t       up_base_offset)                      \
{                                                                                   \
	moe_gate_up_swiglu_impl<QTYPE>(X, gate_w, up_w, expert_ids, moe_act,        \
				       n_tokens, d_model, d_ff_exp, top_k,          \
				       exp_start, exp_end, gate_row_bytes,          \
				       up_row_bytes, gate_exp_stride,               \
				       up_exp_stride, up_base_offset);              \
}

DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_f32,    GGML_F32)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_f16,    GGML_F16)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_bf16,   GGML_BF16)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q4_0,   GGML_Q4_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_0,   GGML_Q5_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_1,   GGML_Q5_1)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q8_0,   GGML_Q8_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q4_k,   GGML_Q4_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_k,   GGML_Q5_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q6_k,   GGML_Q6_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq4_nl,     GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_mlx_q4_g32,  GGML_MLX_Q4_G32)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_mlx_q4_g64,  GGML_MLX_Q4_G64)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_mlx_q4_g128, GGML_MLX_Q4_G128)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_mlx_q8_g32,  GGML_MLX_Q8_G32)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_mlx_q8_g64,  GGML_MLX_Q8_G64)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_mlx_q8_g128, GGML_MLX_Q8_G128)

extern "C" __global__ __launch_bounds__(128) void moe_gate_up_swiglu_generic(const float   *X,
						      const uint8_t *gate_w,
						      const uint8_t *up_w,
						      const int32_t *expert_ids,
						      float         *moe_act,
						      uint32_t       n_tokens,
						      uint32_t       d_model,
						      uint32_t       d_ff_exp,
						      uint32_t       top_k,
						      uint32_t       exp_start,
						      uint32_t       exp_end,
						      uint32_t       gate_type,
						      uint32_t       up_type,
						      uint32_t       gate_row_bytes,
						      uint32_t       up_row_bytes,
						      uint64_t       gate_exp_stride,
						      uint64_t       up_exp_stride,
						      uint64_t       up_base_offset)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_w + static_cast<uint64_t>(le) * gate_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(gate_row_bytes);
	const uint8_t *urow = up_w + up_base_offset + static_cast<uint64_t>(le) * up_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(up_row_bytes);

	const float g = dot_quant_row_any(gate_type, xt, grow, d_model, lane);
	const float u = dot_quant_row_any(up_type,   xt, urow, d_model, lane);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] =
			silu_f32(g) * u;
}

/*
 * moe_down_weighted_reduce_<quant>:
 *   Grid: (ceil(d_model / 4), n_tokens, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_down_weighted_reduce_impl(const float   *moe_act,
							      const uint8_t *down_w,
							      const int32_t *expert_ids,
							      const float   *expert_weights,
							      float         *out,
							      uint32_t       n_tokens,
							      uint32_t       d_model,
							      uint32_t       d_ff_exp,
							      uint32_t       top_k,
							      uint32_t       exp_start,
							      uint32_t       exp_end,
							      uint32_t       down_row_bytes,
							      uint64_t       down_exp_stride)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t       = blockIdx.y;
	if (r >= d_model || t >= n_tokens)
		return;

	float acc = 0.0f;
	for (uint32_t s = 0u; s < top_k; s++) {
		const uint32_t tk = t * top_k + s;
		const int32_t eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue;
		const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
		const float   *act  = moe_act + static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp);
		const uint8_t *drow = down_w + static_cast<uint64_t>(le) * down_exp_stride +
				      static_cast<uint64_t>(r) * static_cast<uint64_t>(down_row_bytes);
		const float dv = dot_quant_row_wave32<QTYPE>(act, drow, d_ff_exp, lane);
		acc = fmaf(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + static_cast<uint64_t>(r)] = acc;
}

#define DEFINE_MOE_DOWN_HIP(NAME, QTYPE)                                             \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *moe_act,       \
				const uint8_t *down_w,                               \
				const int32_t *expert_ids,                           \
				const float   *expert_weights,                       \
				float         *out,                                  \
				uint32_t       n_tokens,                             \
				uint32_t       d_model,                              \
				uint32_t       d_ff_exp,                             \
				uint32_t       top_k,                                \
				uint32_t       exp_start,                            \
				uint32_t       exp_end,                              \
				uint32_t       down_row_bytes,                       \
				uint64_t       down_exp_stride)                      \
{                                                                                    \
	moe_down_weighted_reduce_impl<QTYPE>(moe_act, down_w, expert_ids,            \
					     expert_weights, out, n_tokens,          \
					     d_model, d_ff_exp, top_k, exp_start,    \
					     exp_end, down_row_bytes,                \
					     down_exp_stride);                       \
}

DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_f32,    GGML_F32)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_f16,    GGML_F16)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_bf16,   GGML_BF16)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q4_0,   GGML_Q4_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_0,   GGML_Q5_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_1,   GGML_Q5_1)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q8_0,   GGML_Q8_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q4_k,   GGML_Q4_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_k,   GGML_Q5_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q6_k,   GGML_Q6_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq4_nl,     GGML_IQ4_NL)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_mlx_q4_g32,  GGML_MLX_Q4_G32)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_mlx_q4_g64,  GGML_MLX_Q4_G64)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_mlx_q4_g128, GGML_MLX_Q4_G128)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_mlx_q8_g32,  GGML_MLX_Q8_G32)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_mlx_q8_g64,  GGML_MLX_Q8_G64)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_mlx_q8_g128, GGML_MLX_Q8_G128)

/*
 * shared_expert_gate_add:
 *   Grid: (n_tokens, 1, 1), Block: (256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void shared_expert_gate_add(const float *x_norm,
						  const float *gate_w,
						  const float *shexp_out,
						  float       *moe_out,
						  uint32_t     n_tokens,
						  uint32_t     d_model,
						  uint32_t     has_gate)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (t >= n_tokens)
		return;

	__shared__ float sh_red[32];
	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	float g = 1.0f;

	if (has_gate != 0u) {
		float d_acc = 0.0f;
		for (uint32_t i = tid; i < d_model; i += tg_size)
			d_acc = fmaf(x_norm[base + i], gate_w[i], d_acc);
		d_acc = wave32_sum(d_acc);
		if (lane == 0u)
			sh_red[warp] = d_acc;
		__syncthreads();

		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_red[0] = sigmoid_f32(v);
		}
		__syncthreads();
		g = sh_red[0];
	}

	for (uint32_t i = tid; i < d_model; i += tg_size)
		moe_out[base + i] = fmaf(g, shexp_out[base + i], moe_out[base + i]);
}

/* -------------------------------------------------------------------------- */
/* 11. Qwen4Exp mHC (Low-Rank Hyper-Connections) Kernels                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void mhc_broadcast_embed(const float *emb,
					       float       *res_hc,
					       uint32_t     n_tokens,
					       uint32_t     hc_mult,
					       uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * hc_mult * d_model;
	if (gid >= total)
		return;
	const uint32_t d  = gid % d_model;
	const uint32_t tc = gid / d_model;
	const uint32_t t  = tc / hc_mult;
	res_hc[gid] = emb[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + static_cast<uint64_t>(d)];
}

extern "C" __global__ __launch_bounds__(256) void mhc_rmsnorm(const float *res_hc,
				       const float *w_norm,
				       float       *xn,
				       uint32_t     n_tokens,
				       uint32_t     hc_mult,
				       uint32_t     d_model,
				       float        eps,
				       uint32_t     x_elem_offset)
{
	const uint32_t row     = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (row >= n_tokens * hc_mult)
		return;

	const uint32_t c = row % hc_mult;
	const float *xr = res_hc + static_cast<uint64_t>(x_elem_offset) +
			  static_cast<uint64_t>(row) * static_cast<uint64_t>(d_model);
	const float *wr = w_norm + static_cast<uint64_t>(c) * static_cast<uint64_t>(d_model);
	float       *yr = xn + static_cast<uint64_t>(row) * static_cast<uint64_t>(d_model);

	float ss = 0.0f;
	for (uint32_t i = tid; i < d_model; i += tg_size) {
		const float v = xr[i];
		ss = fmaf(v, v, ss);
	}
	ss = wave32_sum(ss);
	__shared__ float sh_sum[32];
	if (lane == 0u)
		sh_sum[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_sum[lane] : 0.0f;
		val = wave32_sum(val);
		if (lane == 0u)
			sh_sum[0] = rsqrtf(val / static_cast<float>(d_model) + eps);
	}
	__syncthreads();

	const float inv = sh_sum[0];
	for (uint32_t i = tid; i < d_model; i += tg_size)
		yr[i] = xr[i] * inv * wr[i];
}

extern "C" __global__ __launch_bounds__(256) void mhc_split_scale_silu(const float *fused,
						float       *lo,
						float       *inject,
						uint32_t     n_tokens,
						uint32_t     low_rank,
						uint32_t     hc_mult,
						uint32_t     is_fused,
						uint32_t     has_inject)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	const float inv_hc = 1.0f / static_cast<float>(hc_mult);
	if (is_fused != 0u) {
		const uint32_t row_w = low_rank + hc_mult;
		const uint32_t total = n_tokens * row_w;
		if (gid >= total)
			return;
		const uint32_t t = gid / row_w;
		const uint32_t c = gid % row_w;
		const float v = fused[gid] * inv_hc;
		if (c < low_rank)
			lo[static_cast<uint64_t>(t) * low_rank + c] = silu_f32(v);
		else if (has_inject != 0u)
			inject[static_cast<uint64_t>(t) * hc_mult + (c - low_rank)] = v;
	} else {
		const uint32_t n_lo = n_tokens * low_rank;
		const uint32_t n_in = (has_inject != 0u) ? (n_tokens * hc_mult) : 0u;
		if (gid < n_lo)
			lo[gid] = silu_f32(lo[gid] * inv_hc);
		else if (gid < n_lo + n_in)
			inject[gid - n_lo] *= inv_hc;
	}
}

extern "C" __global__ __launch_bounds__(256) void mhc_mix_gated(const float *xn,
					 const float *gate,
					 float       *mixed,
					 uint32_t     n_tokens,
					 uint32_t     hc_mult,
					 uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * d_model;
	if (gid >= total)
		return;

	const uint32_t t = gid / d_model;
	const uint32_t d = gid % d_model;
	const uint64_t t_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) *
				static_cast<uint64_t>(d_model) + static_cast<uint64_t>(d);
	float acc = 0.0f;
	for (uint32_t c = 0u; c < hc_mult; c++) {
		const uint64_t idx = t_base + static_cast<uint64_t>(c) * static_cast<uint64_t>(d_model);
		acc = fmaf(xn[idx], sigmoid_f32(gate[idx]), acc);
	}
	mixed[gid] = acc / static_cast<float>(hc_mult);
}

extern "C" __global__ __launch_bounds__(256) void mhc_post_combine(float       *res_hc,
					    const float *block_out,
					    const float *inject,
					    uint32_t     n_tokens,
					    uint32_t     hc_mult,
					    uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * hc_mult * d_model;
	if (gid >= total)
		return;

	const uint32_t d  = gid % d_model;
	const uint32_t tc = gid / d_model;
	const uint32_t t  = tc / hc_mult;
	const float scale = 2.0f * sigmoid_f32(inject[tc]);
	res_hc[gid] = fmaf(scale, block_out[static_cast<uint64_t>(t) * d_model + d], res_hc[gid]);
}

extern "C" __global__ __launch_bounds__(256) void mhc_mean_collapse(const float *res_hc,
					     float       *out,
					     uint32_t     n_tokens,
					     uint32_t     hc_mult,
					     uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * d_model;
	if (gid >= total)
		return;
	const uint32_t t = gid / d_model;
	const uint32_t d = gid % d_model;
	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) *
			      static_cast<uint64_t>(d_model) + static_cast<uint64_t>(d);
	float acc = 0.0f;
	for (uint32_t c = 0u; c < hc_mult; c++)
		acc += res_hc[base + static_cast<uint64_t>(c) * static_cast<uint64_t>(d_model)];
	out[gid] = acc / static_cast<float>(hc_mult);
}

/* -------------------------------------------------------------------------- */
/* 12. Qwen4Exp QSA (Sparse Indexer Attention) Kernels                        */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void qsa_write_raw_k(const float *k_idx,
					   float       *idx_k_raw,
					   uint32_t     n_tokens,
					   uint32_t     idx_dim,
					   uint32_t     pos)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * idx_dim;
	if (gid >= total)
		return;
	const uint32_t t = gid / idx_dim;
	const uint32_t d = gid % idx_dim;
	idx_k_raw[static_cast<uint64_t>(pos + t) * static_cast<uint64_t>(idx_dim) + d] = k_idx[gid];
}

/*
 * qsa_pool_keys:
 *   Grid: (n_blocks, 1, 1), Block: (128, 1, 1)
 *   Dynamic shared memory: idx_dim * sizeof(float)
 */
extern "C" __global__ __launch_bounds__(256) void qsa_pool_keys(const float *idx_k_raw,
					 const float *k_norm_w,
					 float       *idx_k_pool,
					 uint32_t     b_start,
					 uint32_t     n_blocks,
					 uint32_t     kpool,
					 uint32_t     idx_dim,
					 uint32_t     idx_rdim,
					 uint32_t     has_norm,
					 float        eps,
					 float        rope_theta)
{
	const uint32_t bi      = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (bi >= n_blocks)
		return;

	extern __shared__ float k_sh[];
	__shared__ float sh_red[32];

	const uint32_t b = b_start + bi;
	const uint64_t raw_base = static_cast<uint64_t>(b) * static_cast<uint64_t>(kpool) *
				  static_cast<uint64_t>(idx_dim);
	const float inv_kp = 1.0f / static_cast<float>(kpool);

	float ss = 0.0f;
	for (uint32_t d = tid; d < idx_dim; d += tg_size) {
		float acc = 0.0f;
		for (uint32_t m = 0u; m < kpool; m++)
			acc += idx_k_raw[raw_base + static_cast<uint64_t>(m) * idx_dim + d];
		const float mv = acc * inv_kp;
		k_sh[d] = mv;
		ss = fmaf(mv, mv, ss);
	}

	if (has_norm != 0u) {
		ss = wave32_sum(ss);
		if (lane == 0u)
			sh_red[warp] = ss;
		__syncthreads();
		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_red[0] = rsqrtf(v / static_cast<float>(idx_dim) + eps);
		}
		__syncthreads();
		const float inv = sh_red[0];
		for (uint32_t d = tid; d < idx_dim; d += tg_size)
			k_sh[d] = k_sh[d] * inv * k_norm_w[d];
	}
	__syncthreads();

	/* NeoX RoPE at position b * kpool */
	const uint32_t half_r = idx_rdim >> 1;
	const float pos_f = static_cast<float>(b * kpool);
	for (uint32_t i = tid; i < half_r; i += tg_size) {
		const float freq = 1.0f / powf(rope_theta, 2.0f * static_cast<float>(i) / static_cast<float>(idx_rdim));
		const float ang  = pos_f * freq;
		const float c    = cosf(ang);
		const float s    = sinf(ang);
		const float x0   = k_sh[i];
		const float x1   = k_sh[i + half_r];
		k_sh[i]          = x0 * c - x1 * s;
		k_sh[i + half_r] = x0 * s + x1 * c;
	}
	__syncthreads();

	float *dst = idx_k_pool + static_cast<uint64_t>(b) * static_cast<uint64_t>(idx_dim);
	for (uint32_t d = tid; d < idx_dim; d += tg_size)
		dst[d] = k_sh[d];
}

/*
 * qsa_select_blocks:
 *   Grid: (n_tokens, 1, 1), Block: (256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void qsa_select_blocks(const float *q_idx,
					     const float *idx_k_pool,
					     float       *scores_buf,
					     uint32_t    *sel_blocks,
					     uint32_t    *sel_counts,
					     uint32_t     n_tokens,
					     uint32_t     pos,
					     uint32_t     idx_n_heads,
					     uint32_t     idx_dim,
					     uint32_t     kpool,
					     uint32_t     top_k_tok,
					     uint32_t     n_select_blocks,
					     uint32_t     max_blocks,
					     float        scale)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;

	if (t >= n_tokens)
		return;

	const uint32_t seq_len = pos + t + 1u;
	if (seq_len <= top_k_tok) {
		if (tid == 0u)
			sel_counts[t] = 0xFFFFFFFFu;
		return;
	}

	const uint32_t n_full_blocks = seq_len / kpool;
	const uint32_t k_sel = (n_select_blocks < n_full_blocks) ? n_select_blocks : n_full_blocks;
	float       *sc_row = scores_buf + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_blocks);
	const float *qt     = q_idx + static_cast<uint64_t>(t) * static_cast<uint64_t>(idx_n_heads) *
			      static_cast<uint64_t>(idx_dim);

	for (uint32_t b = tid; b < n_full_blocks; b += tg_size) {
		const float *kb = idx_k_pool + static_cast<uint64_t>(b) * static_cast<uint64_t>(idx_dim);
		float s_sum = 0.0f;
		for (uint32_t h = 0u; h < idx_n_heads; h++) {
			const float *qh = qt + static_cast<uint64_t>(h) * static_cast<uint64_t>(idx_dim);
			float d_acc = 0.0f;
			for (uint32_t d = 0u; d < idx_dim; d++)
				d_acc = fmaf(qh[d], kb[d], d_acc);
			if (d_acc > 0.0f)
				s_sum += d_acc;
		}
		sc_row[b] = s_sum * scale;
	}
	__syncthreads();

	if (warp == 0u) {
		uint32_t *dst = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(n_select_blocks);
		for (uint32_t k = 0u; k < k_sel; k++) {
			float    best_v = -INFINITY;
			uint32_t best_b = 0xFFFFFFFFu;
			for (uint32_t b = lane; b < n_full_blocks; b += 32u) {
				const float v = sc_row[b];
				if (v > best_v || (v == best_v && b < best_b)) {
					best_v = v;
					best_b = b;
				}
			}
			for (uint32_t delta = 16u; delta > 0u; delta >>= 1) {
				const float    ov = __shfl_down(best_v, delta, 32);
				const uint32_t ob = __shfl_down(best_b, delta, 32);
				if (ov > best_v || (ov == best_v && ob < best_b)) {
					best_v = ov;
					best_b = ob;
				}
			}
			if (lane == 0u) {
				if (best_b < n_full_blocks) {
					sc_row[best_b] = -INFINITY;
					dst[k] = best_b;
				} else {
					dst[k] = 0u;
				}
			}
			__threadfence_block();
		}
		if (lane == 0u)
			sel_counts[t] = k_sel;
	}
}

/*
 * gqa_attention_sparse:
 *   Grid: (n_heads, n_tokens, 1), Block: (128, 1, 1) (4 wave32 warps)
 *   Dynamic shared memory: 4 * head_dim * sizeof(float)
 */
extern "C" __global__ __launch_bounds__(128) void gqa_attention_sparse(const float    *q,
						const uint8_t  *k_pool,
						const uint8_t  *v_pool,
						const uint32_t *block_tables,
						const float    *gate,
						const uint32_t *sel_blocks,
						const uint32_t *sel_counts,
						float          *out,
						uint32_t        n_tokens,
						uint32_t        n_heads,
						uint32_t        n_kv_heads,
						uint32_t        head_dim,
						uint32_t        slot_id,
						uint32_t        pos,
						uint32_t        max_blocks_per_slot,
						uint32_t        kv_type_k,
						uint32_t        kv_type_v,
						uint32_t        k_row_bytes,
						uint32_t        v_row_bytes,
						uint32_t        has_output_gate,
						uint32_t        kpool,
						uint32_t        max_select_blocks,
						float           scale)
{
	const uint32_t h       = blockIdx.x;
	const uint32_t t       = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (h >= n_heads || t >= n_tokens)
		return;

	extern __shared__ float sh_o[];

	const uint32_t hd        = head_dim;
	const uint32_t seq_len   = pos + t + 1u;
	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
	const float   *qh        = q + q_base;
	const uint32_t *slot_bt  = block_tables +
				   static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(max_blocks_per_slot);

	float *my_o = sh_o + warp * hd;
	for (uint32_t i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	const uint32_t k_sel         = sel_counts[t];
	const bool     is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint32_t n_full_blocks = seq_len / kpool;
	const uint32_t tail_start    = n_full_blocks * kpool;
	const uint32_t tail_len      = seq_len - tail_start;
	const uint32_t sel_toks      = is_dense ? seq_len : (k_sel * kpool);
	const uint32_t total_attend  = is_dense ? seq_len : (sel_toks + tail_len);
	const uint32_t *my_blocks    = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_select_blocks);

	float m_sg = -INFINITY;
	float l_sg = 0.0f;

	for (uint32_t u = warp; u < total_attend; u += n_warps) {
		uint32_t s = u;
		if (!is_dense) {
			if (u < sel_toks)
				s = my_blocks[u / kpool] * kpool + (u % kpool);
			else
				s = tail_start + (u - sel_toks);
		}
		const uint32_t phys = slot_bt[s >> KV_BLOCK_SHIFT];
		const uint32_t off_in_blk = s & (KV_BLOCK_SIZE - 1u);
		const uint8_t *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
		const uint8_t *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);

		float d_acc = 0.0f;
		for (uint32_t i = lane; i < hd; i += 32u)
			d_acc = fmaf(qh[i], kv_load_elem(kv_type_k, ks, i), d_acc);
		const float sc = warp_sum_32(d_acc) * scale;

		const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
		const float w     = expf(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint32_t i = lane; i < hd; i += 32u)
			my_o[i] = fmaf(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
	}

	__shared__ float sh_m[8];
	__shared__ float sh_l[8];
	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint32_t i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

/* -------------------------------------------------------------------------- */
/* 13. Qwen4Exp PLE (Per-Layer N-Gram Hash Embeddings) Kernels                */
/* -------------------------------------------------------------------------- */

/*
 * ple_gate_value:
 *   Grid: (hc_mult * n_groups, n_tokens, 1), Block: (<= 256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void ple_gate_value(const float *ple_key,
					  const float *ple_val,
					  const float *hidden,
					  const float *k_norm_w,
					  const float *h_norm_w,
					  float       *gated_out,
					  uint32_t     n_tokens,
					  uint32_t     hc_mult,
					  uint32_t     d_model,
					  uint32_t     n_groups,
					  uint32_t     key_streams,
					  uint32_t     has_k_norm,
					  uint32_t     has_h_norm,
					  uint32_t     k_norm_per_stream,
					  uint32_t     h_norm_per_stream,
					  float        eps)
{
	const uint32_t cg      = blockIdx.x;
	const uint32_t t       = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (cg >= hc_mult * n_groups || t >= n_tokens)
		return;

	const uint32_t c         = cg / n_groups;
	const uint32_t g         = cg % n_groups;
	const uint32_t group_dim = d_model / n_groups;
	const uint32_t key_c     = (key_streams > 1u) ? c : 0u;

	const uint64_t g_off = static_cast<uint64_t>(g) * static_cast<uint64_t>(group_dim);
	const float *kv = ple_key + (static_cast<uint64_t>(t) * key_streams + key_c) * d_model + g_off;
	const float *hv = hidden  + (static_cast<uint64_t>(t) * hc_mult     + c)     * d_model + g_off;
	const float *vv = ple_val +  static_cast<uint64_t>(t) * d_model + g_off;
	float       *dv = gated_out + (static_cast<uint64_t>(t) * hc_mult   + c)     * d_model + g_off;

	__shared__ float sh_k[32];
	__shared__ float sh_h[32];
	__shared__ float sh_dot[32];

	float k_ss = 0.0f;
	float h_ss = 0.0f;
	for (uint32_t i = tid; i < group_dim; i += tg_size) {
		const float kf = kv[i];
		const float hf = hv[i];
		k_ss = fmaf(kf, kf, k_ss);
		h_ss = fmaf(hf, hf, h_ss);
	}
	k_ss = wave32_sum(k_ss);
	h_ss = wave32_sum(h_ss);
	if (lane == 0u) {
		sh_k[warp] = k_ss;
		sh_h[warp] = h_ss;
	}
	__syncthreads();

	if (warp == 0u) {
		float vk = (lane < n_warps) ? sh_k[lane] : 0.0f;
		float vh = (lane < n_warps) ? sh_h[lane] : 0.0f;
		vk = wave32_sum(vk);
		vh = wave32_sum(vh);
		if (lane == 0u) {
			sh_k[0] = rsqrtf(vk / static_cast<float>(group_dim) + eps);
			sh_h[0] = rsqrtf(vh / static_cast<float>(group_dim) + eps);
		}
	}
	__syncthreads();

	const float k_inv = sh_k[0];
	const float h_inv = sh_h[0];
	const uint64_t kn_base = (k_norm_per_stream != 0u ? static_cast<uint64_t>(c) * d_model : 0ull) + g_off;
	const uint64_t hn_base = (h_norm_per_stream != 0u ? static_cast<uint64_t>(c) * d_model : 0ull) + g_off;

	float dot_kh = 0.0f;
	for (uint32_t i = tid; i < group_dim; i += tg_size) {
		float kn = kv[i] * k_inv;
		float hn = hv[i] * h_inv;
		if (has_k_norm != 0u)
			kn *= k_norm_w[kn_base + i];
		if (has_h_norm != 0u)
			hn *= h_norm_w[hn_base + i];
		dot_kh = fmaf(kn, hn, dot_kh);
	}
	dot_kh = wave32_sum(dot_kh);
	if (lane == 0u)
		sh_dot[warp] = dot_kh;
	__syncthreads();

	if (warp == 0u) {
		float vd = (lane < n_warps) ? sh_dot[lane] : 0.0f;
		vd = wave32_sum(vd);
		if (lane == 0u) {
			const float z = vd * rsqrtf(static_cast<float>(group_dim));
			const float sgn = (z > 0.0f) ? 1.0f : ((z < 0.0f) ? -1.0f : 0.0f);
			sh_dot[0] = sigmoid_f32(sgn * sqrtf(fmaxf(fabsf(z), 1e-6f)));
		}
	}
	__syncthreads();

	const float gate = sh_dot[0];
	for (uint32_t i = tid; i < group_dim; i += tg_size)
		dv[i] = vv[i] * gate;
}

extern "C" __global__ __launch_bounds__(256) void ple_dilated_conv1d_silu(const float *x_in,
						   const float *conv_w,
						   float       *conv_state,
						   float       *x_out,
						   float       *hist_ple_conv,
						   uint32_t     n_tokens,
						   uint32_t     channels,
						   uint32_t     conv_k,
						   uint32_t     dilation,
						   uint32_t     record_history,
						   uint32_t     max_hist_slots,
						   uint32_t     hist_slot_offset)
{
	const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
	if (ch >= channels)
		return;

	const uint32_t dil         = (dilation > 0u) ? dilation : 1u;
	const uint32_t hist_len    = (conv_k > 1u) ? ((conv_k - 1u) * dil) : 0u;
	const uint64_t slot_stride = static_cast<uint64_t>(channels) * static_cast<uint64_t>(hist_len);
	const float   *wc          = conv_w + static_cast<uint64_t>(ch) * static_cast<uint64_t>(conv_k);
	float         *cs          = conv_state + static_cast<uint64_t>(ch) * static_cast<uint64_t>(hist_len);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint64_t idx   = static_cast<uint64_t>(t) * static_cast<uint64_t>(channels) + ch;
		const float    x_cur = x_in[idx];
		float acc = 0.0f;
		if (hist_len > 0u) {
			for (uint32_t m = 0u; m + 1u < conv_k; m++)
				acc = fmaf(cs[m * dil], wc[m], acc);
			acc = fmaf(x_cur, wc[conv_k - 1u], acc);
			for (uint32_t i = 0u; i + 1u < hist_len; i++)
				cs[i] = cs[i + 1u];
			cs[hist_len - 1u] = x_cur;
			const uint32_t slot = hist_slot_offset + t;
			if (record_history != 0u && slot < max_hist_slots) {
				float *hs = hist_ple_conv + static_cast<uint64_t>(slot) * slot_stride +
					    static_cast<uint64_t>(ch) * static_cast<uint64_t>(hist_len);
				for (uint32_t i = 0u; i < hist_len; i++)
					hs[i] = cs[i];
			}
		} else {
			acc = x_cur * wc[0];
		}
		x_out[idx] = silu_f32(acc);
	}
}

extern "C" __global__ __launch_bounds__(256) void ple_add_residual(float       *hidden,
					    const float *gated,
					    const float *conv_out,
					    uint32_t     n_tokens,
					    uint32_t     hc_mult,
					    uint32_t     d_model,
					    uint32_t     conv_streams)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * hc_mult * d_model;
	if (gid >= total)
		return;

	const uint32_t d  = gid % d_model;
	const uint32_t tc = gid / d_model;
	const uint32_t t  = tc / hc_mult;
	const uint64_t c_idx = (conv_streams > 1u)
			       ? static_cast<uint64_t>(gid)
			       : (static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + d);
	hidden[gid] += gated[gid] + conv_out[c_idx];
}
