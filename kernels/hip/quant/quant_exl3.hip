/*
 * Cinder: engine/kernels/quant_exl3.hip
 *
 * Native zero-copy 3-plane ExLlamaV3 (EXL3) HIP 7 kernels for AMD R9700 (gfx1201, Wave32):
 *
 *   W[K, N_pad] = diag(suh) H_K W_q H_N diag(svh)
 *   y[r]        = svh[r] * ( H_N ( W_q^T H_K (x . suh) ) )[r]      (H = I (x) H_128, orthonormal)
 *
 * Reads the raw safetensors planes directly with coalesced 32-lane wave32 dq8 tile staging and
 * 64-bit register shift-window decoding across all 27 valid (halves, codebook) combinations, plus
 * compile-time specialization for the four hot production formats (4bpw mcg, 3bpw mcg, 2.5bpw mul1,
 * 2bpw mcg):
 *     - plane 0: trellis (const uint8_t *) I16 tiles [K / 16, N_pad / 16, 8 * halves]
 *     - plane 1: suh     (const uint8_t *) F16 / BF16 / F32 input vector  [K]
 *     - plane 2: svh     (const uint8_t *) F16 / BF16 / F32 output vector [N_pad]
 *
 * Kernels:
 *     - matmul_exl3_gemv (+ hot combos)        single-pass decode GEMV (coalesced wave32 dq8)
 *     - matmul_exl3_gemv_splitk (+ hot combos) deterministic Split-K GEMV partial pass
 *     - matmul_exl3_splitk_reduce              deterministic Split-K reduce + zero-barrier FWHT + svh/bias
 *     - matmul_exl3_wmma (+ hot combos)        64 x 128 matrix-core prefill GEMM (coalesced dq8 strips)
 *     - moe_gate_up_swiglu_exl3 (+ hot combos) per (token, slot) gate + up + SwiGLU (separate or fused)
 *     - moe_down_weighted_reduce_exl3          single-pass fallback per-token down + weighted reduce
 *     - moe_down_exl3_partial (+ hot combos)   top_k-parallel + Split-K MoE down partial pass
 *     - moe_down_exl3_reduce                   deterministic top_k + Split-K reduce + zero-barrier FWHT
 *     - moe_grouped_gate_up_swiglu_exl3_wmma   token-grouped matrix-core gate + up + SwiGLU
 *     - moe_grouped_down_exl3_wmma             token-grouped matrix-core down
 *
 * Every cross-lane shuffle/transform goes through hip_common.hip (wave32_shfl, wave32_shfl_xor,
 * wave32_fwht_128) and the WMMA fragment layout through hip_wmma.hip.
 */
#ifndef CINDER_QUANT_EXL3_HIP
#define CINDER_QUANT_EXL3_HIP

#include "hip/core/hip_common.hip"

static constexpr uint32_t EXL3_CB_INST3   = 0u;
static constexpr uint32_t EXL3_CB_MCG     = 1u;
static constexpr uint32_t EXL3_CB_MUL1    = 2u;
static constexpr uint32_t EXL3_CB_GENERIC = 3u;
static constexpr uint32_t EXL3_HAD        = 128u; /* Hadamard block == output columns per workgroup */
static constexpr uint32_t EXL3_XLD        = 128u; /* LDS row pitch (elements) of rotated activation tile */

/* -------------------------------------------------------------------------- */
/* Procedural codebooks & coalesced 32-lane wave32 dq8 bitstream decoder      */
/* -------------------------------------------------------------------------- */

/*
 * Procedural codebook state -> FP16, bit-exact with cinder::exl3_codebook_f16_bits:
 *   3inst: x = s * 89226354 + 64248484      mcg: x = s * 0xCBAC1FED
 *          m = (x & 0x8FFF8FFF) ^ 0x3B603B60,  value = f16(m_lo) + f16(m_hi)
 *   mul1:  x = s * 0x83DCD12D,  h = 1024 + sum of the 4 bytes of x,
 *          value = f16(h * f16(0x1EEE) + f16(0xC931))
 * When CB < EXL3_CB_GENERIC, the branch collapses at compile time.
 */
template <uint32_t CB>
__device__ __forceinline__ gpu_f16 exl3_codebook_f16_t(uint32_t s, uint32_t runtime_cb)
{
	const uint32_t cb = (CB < EXL3_CB_GENERIC) ? CB : runtime_cb;
	if (cb == EXL3_CB_MUL1) {
		const uint32_t x  = s * 0x83DCD12Du;
		const uint32_t h  = 1024u + (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
		const float    f0 = f16_bits_to_f32(0x1EEEu);
		const float    f1 = f16_bits_to_f32(0xC931u);
		return gpu_f16_from_bits(f32_to_f16_bits(static_cast<float>(h) * f0 + f1));
	}
	const uint32_t x = (cb == EXL3_CB_MCG) ? (s * 0xCBAC1FEDu) : (s * 89226354u + 64248484u);
	const uint32_t m = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
	return gpu_f16_add(gpu_f16_from_bits(static_cast<uint16_t>(m & 0xFFFFu)),
			   gpu_f16_from_bits(static_cast<uint16_t>(m >> 16)));
}

#ifdef __CUDACC__
template <uint32_t CB>
__device__ __forceinline__ float2 exl3_codebook_pair_f32_t(uint32_t s0, uint32_t s1)
{
	static_assert(CB == EXL3_CB_MCG || CB == EXL3_CB_INST3, "paired half2 decode is for mcg/3inst");
	const uint32_t x0 = (CB == EXL3_CB_MCG) ? (s0 * 0xCBAC1FEDu) : (s0 * 89226354u + 64248484u);
	const uint32_t x1 = (CB == EXL3_CB_MCG) ? (s1 * 0xCBAC1FEDu) : (s1 * 89226354u + 64248484u);
	uint32_t       m0, m1;
	asm("lop3.b32 %0, %1, 0x8fff8fff, 0x3b603b60, 0x6a;" : "=r"(m0) : "r"(x0));
	asm("lop3.b32 %0, %1, 0x8fff8fff, 0x3b603b60, 0x6a;" : "=r"(m1) : "r"(x1));
	const uint32_t a   = __byte_perm(m0, m1, 0x5410u);
	const uint32_t b   = __byte_perm(m0, m1, 0x7632u);
	__half2 ha, hb;
	gpu_memcpy(&ha, &a, sizeof(ha));
	gpu_memcpy(&hb, &b, sizeof(hb));
	return __half22float2(__hadd2(ha, hb));
}
#endif

/*
 * Precomputed per-lane bitstream descriptor for one 16 x 16 tile:
 * Stream position p = (lane << 3) | j (lane = 0..31, j = 0..7) maps to
 *   tk = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1)
 *   tn = (lane >> 2) + 8 * (j >> 2)
 * All 8 consecutive states of one lane occupy one contiguous window of <= 72 bits inside the
 * 128 * halves-bit tile ring, with bit offset delta(j) = (j * halves + (j & 1)) >> 1 for BOTH
 * even and odd halves.
 */
struct Exl3LaneDesc {
	uint32_t w0;
	uint32_t w1;
	uint32_t w2;
	uint32_t w3;
	uint32_t bit_off;
};

__device__ __forceinline__ Exl3LaneDesc exl3_make_lane_desc(uint32_t halves, uint32_t lane)
{
	const uint32_t n32  = 4u * halves;
	const uint32_t ring = 128u * halves;
	const uint32_t q    = 8u * lane + 1u;
	const uint32_t end0 = ((halves & 1u) == 0u) ? (q * (halves >> 1)) : ((q * halves - 1u) >> 1);
	const uint32_t st0  = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring - 16u);
	Exl3LaneDesc   d;
	d.w0      = st0 >> 5;
	d.bit_off = st0 & 31u;
	d.w1      = (d.w0 + 1u == n32) ? 0u : (d.w0 + 1u);
	d.w2      = (d.w1 + 1u == n32) ? 0u : (d.w1 + 1u);
	d.w3      = (d.w2 + 1u == n32) ? 0u : (d.w2 + 1u);
	return d;
}

template <uint32_t HALVES>
__device__ __forceinline__ void exl3_dq8_load_bits(const uint32_t     *tile_w32,
						   uint32_t            runtime_halves,
						   uint32_t            lane,
						   const Exl3LaneDesc &d,
						   uint32_t           &s0,
						   uint32_t           &s1,
						   uint32_t           &s2)
{
	if constexpr (HALVES == 8u) {
		/* 4.00 bpw: n32 == 32, bit_off == 20, w0 == (lane - 1) & 31, w1 == lane, a2 unused. */
		(void)runtime_halves;
		(void)d;
		const uint32_t raw = tile_w32[lane];
		const uint32_t a0  = wave32_shfl(raw, static_cast<int>((lane - 1u) & 31u));
		s0 = (a0 << 20u) | (raw >> 12u);
		s1 = raw << 20u;
		s2 = 0u;
		return;
	}
	const uint32_t h   = (HALVES != 0u) ? HALVES : runtime_halves;
	const uint32_t n32 = 4u * h;
	uint32_t       a0, a1, a2, a3;
	if (h <= 8u) {
		const uint32_t raw = (lane < n32) ? tile_w32[lane] : 0u;
		a0 = wave32_shfl(raw, static_cast<int>(d.w0));
		a1 = wave32_shfl(raw, static_cast<int>(d.w1));
		a2 = (h > 4u) ? wave32_shfl(raw, static_cast<int>(d.w2)) : 0u;
		a3 = 0u;
	} else {
		const uint32_t raw0 = tile_w32[lane];
		const uint32_t raw1 = (lane + 32u < n32) ? tile_w32[lane + 32u] : 0u;
		const int      l0   = static_cast<int>(d.w0 & 31u);
		const int      l1   = static_cast<int>(d.w1 & 31u);
		const int      l2   = static_cast<int>(d.w2 & 31u);
		const uint32_t r0_0 = wave32_shfl(raw0, l0);
		const uint32_t r1_0 = wave32_shfl(raw1, l0);
		a0                  = (d.w0 < 32u) ? r0_0 : r1_0;
		const uint32_t r0_1 = wave32_shfl(raw0, l1);
		const uint32_t r1_1 = wave32_shfl(raw1, l1);
		a1                  = (d.w1 < 32u) ? r0_1 : r1_1;
		const uint32_t r0_2 = wave32_shfl(raw0, l2);
		const uint32_t r1_2 = wave32_shfl(raw1, l2);
		a2                  = (d.w2 < 32u) ? r0_2 : r1_2;
		if (h >= 14u) {
			const int      l3   = static_cast<int>(d.w3 & 31u);
			const uint32_t r0_3 = wave32_shfl(raw0, l3);
			const uint32_t r1_3 = wave32_shfl(raw1, l3);
			a3                  = (d.w3 < 32u) ? r0_3 : r1_3;
		} else {
			a3 = 0u;
		}
	}
	if (d.bit_off == 0u) {
		s0 = a0;
		s1 = a1;
		s2 = a2;
	} else {
		const uint32_t rsh = 32u - d.bit_off;
		s0                 = (a0 << d.bit_off) | (a1 >> rsh);
		s1                 = (a1 << d.bit_off) | (a2 >> rsh);
		s2                 = (h >= 14u) ? ((a2 << d.bit_off) | (a3 >> rsh)) : 0u;
	}
}

__device__ __forceinline__ uint32_t exl3_extract_u16(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t bit_pos)
{
	if (bit_pos <= 16u)
		return (s0 >> (16u - bit_pos)) & 0xFFFFu;
	if (bit_pos < 32u)
		return ((s0 << (bit_pos - 16u)) | (s1 >> (48u - bit_pos))) & 0xFFFFu;
	const uint32_t bp = bit_pos - 32u;
	if (bp <= 16u)
		return (s1 >> (16u - bp)) & 0xFFFFu;
	return ((s1 << (bp - 16u)) | (s2 >> (48u - bp))) & 0xFFFFu;
}

template <uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void exl3_dq8_tile_fma(const uint32_t     *tile_w32,
						  uint32_t            runtime_halves,
						  uint32_t            runtime_cb,
						  uint32_t            lane,
						  const Exl3LaneDesc &desc,
						  float               x0,
						  float               x1,
						  float               x2,
						  float               x3,
						  float              &acc_lo,
						  float              &acc_hi)
{
	const uint32_t h = (HALVES != 0u) ? HALVES : runtime_halves;
	uint32_t       s0, s1, s2;
	exl3_dq8_load_bits<HALVES>(tile_w32, h, lane, desc, s0, s1, s2);
	const float xs[4] = {x0, x1, x2, x3};
	if constexpr (HALVES != 0u && HALVES <= 12u) {
		const uint64_t buf64 = (static_cast<uint64_t>(s0) << 32) | static_cast<uint64_t>(s1);
#ifdef __CUDACC__
		if constexpr (CB == EXL3_CB_MCG || CB == EXL3_CB_INST3) {
#pragma unroll
			for (uint32_t j = 0u; j < 4u; j++) {
				const uint32_t jj    = j + 4u;
				const uint32_t bp_lo = (j * HALVES + (j & 1u)) >> 1;
				const uint32_t bp_hi = (jj * HALVES + (jj & 1u)) >> 1;
				const uint32_t st_lo = static_cast<uint32_t>((buf64 >> (48u - bp_lo)) & 0xFFFFull);
				const uint32_t st_hi = static_cast<uint32_t>((buf64 >> (48u - bp_hi)) & 0xFFFFull);
				const float2   wf    = exl3_codebook_pair_f32_t<CB>(st_lo, st_hi);
				acc_lo = fmaf(wf.x, xs[j], acc_lo);
				acc_hi = fmaf(wf.y, xs[j], acc_hi);
			}
		} else
#endif
		{
#pragma unroll
			for (uint32_t j = 0u; j < 4u; j++) {
				const uint32_t bp = (j * HALVES + (j & 1u)) >> 1;
				const gpu_f16  w  = exl3_codebook_f16_t<CB>(
					static_cast<uint32_t>((buf64 >> (48u - bp)) & 0xFFFFull), runtime_cb);
				acc_lo = fmaf(gpu_f16_to_f32(w), xs[j], acc_lo);
			}
#pragma unroll
			for (uint32_t j = 0u; j < 4u; j++) {
				const uint32_t jj = j + 4u;
				const uint32_t bp = (jj * HALVES + (jj & 1u)) >> 1;
				const gpu_f16  w  = exl3_codebook_f16_t<CB>(
					static_cast<uint32_t>((buf64 >> (48u - bp)) & 0xFFFFull), runtime_cb);
				acc_hi = fmaf(gpu_f16_to_f32(w), xs[j], acc_hi);
			}
		}
	} else {
		if (h <= 12u) {
			const uint64_t buf64 = (static_cast<uint64_t>(s0) << 32) | static_cast<uint64_t>(s1);
#pragma unroll
			for (uint32_t j = 0u; j < 4u; j++) {
				const uint32_t bp = (j * h + (j & 1u)) >> 1;
				const gpu_f16  w  = exl3_codebook_f16_t<CB>(
					static_cast<uint32_t>((buf64 >> (48u - bp)) & 0xFFFFull), runtime_cb);
				acc_lo = fmaf(gpu_f16_to_f32(w), xs[j], acc_lo);
			}
#pragma unroll
			for (uint32_t j = 0u; j < 4u; j++) {
				const uint32_t jj = j + 4u;
				const uint32_t bp = (jj * h + (jj & 1u)) >> 1;
				const gpu_f16  w  = exl3_codebook_f16_t<CB>(
					static_cast<uint32_t>((buf64 >> (48u - bp)) & 0xFFFFull), runtime_cb);
				acc_hi = fmaf(gpu_f16_to_f32(w), xs[j], acc_hi);
			}
			return;
		}
#pragma unroll
		for (uint32_t j = 0u; j < 4u; j++) {
			const uint32_t bp = (j * h + (j & 1u)) >> 1;
			const gpu_f16  w  = exl3_codebook_f16_t<CB>(exl3_extract_u16(s0, s1, s2, bp), runtime_cb);
			acc_lo            = fmaf(gpu_f16_to_f32(w), xs[j], acc_lo);
		}
#pragma unroll
		for (uint32_t j = 0u; j < 4u; j++) {
			const uint32_t jj = j + 4u;
			const uint32_t bp = (jj * h + (jj & 1u)) >> 1;
			const gpu_f16  w  = exl3_codebook_f16_t<CB>(exl3_extract_u16(s0, s1, s2, bp), runtime_cb);
			acc_hi            = fmaf(gpu_f16_to_f32(w), xs[j], acc_hi);
		}
	}
}

/*
 * Reduce a wave32's 2-tile (32-column) lane accumulators across the 4 K-lanes (lane & 3) and
 * write the 32 contiguous columns into dst[wave * 32 + 0 .. 31] (LDS or global partial buffer).
 */
__device__ __forceinline__ void exl3_dq8_reduce_pair_store(float   *dst,
							   uint32_t wave,
							   uint32_t lane,
							   float    acc0_lo,
							   float    acc0_hi,
							   float    acc1_lo,
							   float    acc1_hi)
{
	acc0_lo += wave32_shfl_xor(acc0_lo, 1);
	acc0_lo += wave32_shfl_xor(acc0_lo, 2);
	acc0_hi += wave32_shfl_xor(acc0_hi, 1);
	acc0_hi += wave32_shfl_xor(acc0_hi, 2);
	acc1_lo += wave32_shfl_xor(acc1_lo, 1);
	acc1_lo += wave32_shfl_xor(acc1_lo, 2);
	acc1_hi += wave32_shfl_xor(acc1_hi, 1);
	acc1_hi += wave32_shfl_xor(acc1_hi, 2);
	const uint32_t k_grp = lane & 3u;
	const uint32_t tn_lo = lane >> 2;
	float          val;
	if (k_grp == 0u)
		val = acc0_lo;
	else if (k_grp == 1u)
		val = acc0_hi;
	else if (k_grp == 2u)
		val = acc1_lo;
	else
		val = acc1_hi;
	dst[wave * 32u + k_grp * 8u + tn_lo] = val;
}

/* -------------------------------------------------------------------------- */
/* Operand descriptor & rotation / strip helpers                              */
/* -------------------------------------------------------------------------- */

struct Exl3Op {
	const uint32_t *trellis;   /* selected expert's tile array, u32 words */
	const uint8_t  *suh;       /* selected expert's suh plane (stride 0 = shared) */
	const uint8_t  *svh;       /* selected expert's svh plane */
	uint32_t        ntn;       /* N_pad / 16: tile columns per K tile row */
	uint32_t        nt_off;    /* extra tile column offset (fused up half) */
	uint32_t        col_off;   /* extra svh element offset (fused up half) */
	uint32_t        halves;    /* 2 * bits per weight */
	uint32_t        codebook;  /* 0 = 3inst, 1 = mcg, 2 = mul1 */
	uint32_t        suh_dtype; /* PLANE_F32 / PLANE_F16 / PLANE_BF16 */
	uint32_t        svh_dtype;
};

__device__ __forceinline__ Exl3Op exl3_make_op(const uint8_t *trellis,
					       const uint8_t *suh,
					       const uint8_t *svh,
					       uint64_t       le,
					       uint64_t       trellis_stride,
					       uint64_t       suh_stride,
					       uint64_t       svh_stride,
					       uint32_t       n_pad,
					       uint32_t       halves,
					       uint32_t       codebook,
					       uint32_t       suh_dtype,
					       uint32_t       svh_dtype,
					       uint32_t       nt_off,
					       uint32_t       col_off)
{
	Exl3Op op;
	op.trellis   = reinterpret_cast<const uint32_t *>(trellis + le * trellis_stride);
	op.suh       = suh + le * suh_stride;
	op.svh       = svh + le * svh_stride;
	op.ntn       = n_pad >> 4;
	op.nt_off    = nt_off;
	op.col_off   = col_off;
	op.halves    = halves;
	op.codebook  = codebook;
	op.suh_dtype = suh_dtype;
	op.svh_dtype = svh_dtype;
	return op;
}

/* v[i] = xrow[k + i] * suh[k + i], i = 0..3 (k % 4 == 0, xrow 16-byte aligned at k). */
__device__ __forceinline__ void exl3_load_rot_input(float         (&v)[4],
						    const float   *xrow,
						    const uint8_t *suh,
						    uint32_t       suh_dtype,
						    uint32_t       k)
{
	const float4 xv = *reinterpret_cast<const float4 *>(xrow + k);
	if (suh_dtype == PLANE_F16 && (reinterpret_cast<uintptr_t>(suh) & 7u) == 0u) {
		const ushort4 sv = *reinterpret_cast<const ushort4 *>(suh + static_cast<uint64_t>(k) * 2ull);
		v[0] = xv.x * f16_bits_to_f32(sv.x);
		v[1] = xv.y * f16_bits_to_f32(sv.y);
		v[2] = xv.z * f16_bits_to_f32(sv.z);
		v[3] = xv.w * f16_bits_to_f32(sv.w);
	} else if (suh_dtype == PLANE_BF16 && (reinterpret_cast<uintptr_t>(suh) & 7u) == 0u) {
		const ushort4 sv = *reinterpret_cast<const ushort4 *>(suh + static_cast<uint64_t>(k) * 2ull);
		v[0] = xv.x * bf16_bits_to_f32(sv.x);
		v[1] = xv.y * bf16_bits_to_f32(sv.y);
		v[2] = xv.z * bf16_bits_to_f32(sv.z);
		v[3] = xv.w * bf16_bits_to_f32(sv.w);
	} else if (suh_dtype == PLANE_F32 && (reinterpret_cast<uintptr_t>(suh) & 15u) == 0u) {
		const float4 sv = *reinterpret_cast<const float4 *>(suh + static_cast<uint64_t>(k) * 4ull);
		v[0] = xv.x * sv.x;
		v[1] = xv.y * sv.y;
		v[2] = xv.z * sv.z;
		v[3] = xv.w * sv.w;
	} else {
		v[0] = xv.x * read_plane_scalar_f32(suh, suh_dtype, k + 0u);
		v[1] = xv.y * read_plane_scalar_f32(suh, suh_dtype, k + 1u);
		v[2] = xv.z * read_plane_scalar_f32(suh, suh_dtype, k + 2u);
		v[3] = xv.w * read_plane_scalar_f32(suh, suh_dtype, k + 3u);
	}
}

/*
 * In-place orthonormal FWHT of buf[128] in LDS. All 128 threads of the block must call it (two
 * barriers); wave 0 transforms the vector in registers.
 */
__device__ __forceinline__ void exl3_fwht_128_lds(float *buf, uint32_t tid)
{
	__syncthreads();
	if (tid < 32u) {
		float v[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++)
			v[i] = buf[4u * tid + i];
		wave32_fwht_128(v);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++)
			buf[4u * tid + i] = v[i];
	}
	__syncthreads();
}

/* Parallel in-place FWHT of two 128-element LDS vectors (wave 0 and wave 1 run concurrently). */
__device__ __forceinline__ void exl3_fwht_128_lds_pair(float *buf0, float *buf1, uint32_t tid)
{
	__syncthreads();
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;
	if (wave < 2u) {
		float *buf = (wave == 0u) ? buf0 : buf1;
		float  v[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++)
			v[i] = buf[4u * lane + i];
		wave32_fwht_128(v);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++)
			buf[4u * lane + i] = v[i];
	}
	__syncthreads();
}

/*
 * Decode a 32 (K) x 64 (N) weight strip into sh_W[n * WMMA_LDS + k] (2 x 4 = 8 tiles starting at
 * tile (kt, nt_base)) using coalesced wave32 dq8 staging: each of the 4 waves decodes 2 tiles and
 * stores 4 packed FP16 pairs (4-byte aligned uint32_t writes) per lane.
 */
template <uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void exl3_decode_tile_strip_64(gpu_f16            *sh_W,
							  const Exl3Op       &op,
							  const Exl3LaneDesc &desc,
							  uint32_t            kt,
							  uint32_t            nt_base,
							  uint32_t            wave,
							  uint32_t            lane)
{
	const uint32_t h       = (HALVES != 0u) ? HALVES : op.halves;
	const uint32_t tk_base = 2u * (lane & 3u);
	const uint32_t tn_lo   = lane >> 2;
	const uint32_t tn_hi   = tn_lo + 8u;

#pragma unroll 1
	for (uint32_t p = 0u; p < 2u; p++) {
		const uint32_t  ti     = wave * 2u + p;
		const uint32_t  kt_off = ti >> 2;
		const uint32_t  nt_off = ti & 3u;
		const uint32_t *tile   = op.trellis + (static_cast<uint64_t>(kt + kt_off) * op.ntn +
						       static_cast<uint64_t>(nt_base + nt_off)) *
							      (4u * h);
		uint32_t s0, s1, s2;
		exl3_dq8_load_bits<HALVES>(tile, h, lane, desc, s0, s1, s2);

		auto decode_pair = [&](uint32_t j0) -> uint32_t {
			uint32_t       st0, st1;
			const uint32_t bp0 = (j0 * h + (j0 & 1u)) >> 1;
			const uint32_t j1  = j0 + 1u;
			const uint32_t bp1 = (j1 * h + (j1 & 1u)) >> 1;
			if (h <= 12u) {
				const uint64_t buf64 =
					(static_cast<uint64_t>(s0) << 32) | static_cast<uint64_t>(s1);
				st0 = static_cast<uint32_t>((buf64 >> (48u - bp0)) & 0xFFFFull);
				st1 = static_cast<uint32_t>((buf64 >> (48u - bp1)) & 0xFFFFull);
			} else {
				st0 = exl3_extract_u16(s0, s1, s2, bp0);
				st1 = exl3_extract_u16(s0, s1, s2, bp1);
			}
			const uint16_t w0 = gpu_f16_to_bits(exl3_codebook_f16_t<CB>(st0, op.codebook));
			const uint16_t w1 = gpu_f16_to_bits(exl3_codebook_f16_t<CB>(st1, op.codebook));
			return static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16);
		};

		gpu_f16 *dst_lo = sh_W + (nt_off * 16u + tn_lo) * WMMA_LDS + kt_off * 16u + tk_base;
		gpu_f16 *dst_hi = sh_W + (nt_off * 16u + tn_hi) * WMMA_LDS + kt_off * 16u + tk_base;
		const uint32_t pk0 = decode_pair(0u);
		gpu_memcpy(dst_lo, &pk0, sizeof(pk0));
		const uint32_t pk1 = decode_pair(2u);
		gpu_memcpy(dst_lo + 8u, &pk1, sizeof(pk1));
		const uint32_t pk2 = decode_pair(4u);
		gpu_memcpy(dst_hi, &pk2, sizeof(pk2));
		const uint32_t pk3 = decode_pair(6u);
		gpu_memcpy(dst_hi + 8u, &pk3, sizeof(pk3));
	}
}
#if CINDER_HAS_NATIVE_I8_WMMA
/*
 * Decode a 32 (K) x 64 (N) EXL3 weight strip into signed INT8 sh_W[n * WMMA_I8_LDS + k] with
 * per-(16-K, N) symmetric scales sh_w_sc[kt_off * 64 + n] for RDNA 4 v_wmma_i32_16x16x16_iu8 (383 TOPS).
 */
template <uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void exl3_decode_tile_strip_64_i8(int8_t             *sh_W,
							     float              *sh_w_sc,
							     const Exl3Op       &op,
							     const Exl3LaneDesc &desc,
							     uint32_t            kt,
							     uint32_t            nt_base,
							     uint32_t            wave,
							     uint32_t            lane)
{
	const uint32_t h       = (HALVES != 0u) ? HALVES : op.halves;
	const uint32_t tk_base = 2u * (lane & 3u);
	const uint32_t tn_lo   = lane >> 2;
	const uint32_t tn_hi   = tn_lo + 8u;

#pragma unroll 1
	for (uint32_t p = 0u; p < 2u; p++) {
		const uint32_t  ti     = wave * 2u + p;
		const uint32_t  kt_off = ti >> 2;
		const uint32_t  nt_off = ti & 3u;
		const uint32_t *tile   = op.trellis + (static_cast<uint64_t>(kt + kt_off) * op.ntn +
						       static_cast<uint64_t>(nt_base + nt_off)) *
							      (4u * h);
		uint32_t s0, s1, s2;
		exl3_dq8_load_bits<HALVES>(tile, h, lane, desc, s0, s1, s2);

		auto decode_f32 = [&](uint32_t j) -> float {
			uint32_t       st;
			const uint32_t bp = (j * h + (j & 1u)) >> 1;
			if (h <= 12u) {
				const uint64_t buf64 =
					(static_cast<uint64_t>(s0) << 32) | static_cast<uint64_t>(s1);
				st = static_cast<uint32_t>((buf64 >> (48u - bp)) & 0xFFFFull);
			} else {
				st = exl3_extract_u16(s0, s1, s2, bp);
			}
			return static_cast<float>(exl3_codebook_f16_t<CB>(st, op.codebook));
		};

		auto pack2_i8 = [](float a, float b, float inv) -> uint16_t {
			const int32_t qa = static_cast<int32_t>(fminf(fmaxf(rintf(a * inv), -127.0f), 127.0f));
			const int32_t qb = static_cast<int32_t>(fminf(fmaxf(rintf(b * inv), -127.0f), 127.0f));
			return static_cast<uint16_t>((qa & 0xFF) | ((qb & 0xFF) << 8));
		};

		/* One 8-K-wide column half (j0 = 0: column tn_lo, j0 = 4: tn_hi) at a time keeps few floats live. */
		auto quantize_half = [&](uint32_t j0, uint32_t col) {
			const float v0 = decode_f32(j0), v1 = decode_f32(j0 + 1u);
			const float v2 = decode_f32(j0 + 2u), v3 = decode_f32(j0 + 3u);
			float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
			amax = fmaxf(amax, wave32_shfl_xor(amax, 1));
			amax = fmaxf(amax, wave32_shfl_xor(amax, 2));
			const float inv = (amax >= 1.0e-30f) ? (127.0f / amax) : 0.0f;
			if ((lane & 3u) == 0u)
				sh_w_sc[kt_off * 64u + col] = amax * (1.0f / 127.0f);
			int8_t        *dst = sh_W + col * WMMA_I8_LDS + kt_off * 16u + tk_base;
			const uint16_t p0  = pack2_i8(v0, v1, inv);
			const uint16_t p1  = pack2_i8(v2, v3, inv);
			__builtin_memcpy(dst,      &p0, sizeof(p0));
			__builtin_memcpy(dst + 8u, &p1, sizeof(p1));
		};
		quantize_half(0u, nt_off * 16u + tn_lo);
		quantize_half(4u, nt_off * 16u + tn_hi);
	}
}
#endif /* CINDER_HAS_NATIVE_I8_WMMA */


/* -------------------------------------------------------------------------- */
/* GEMV block: one token row x 128 output columns x [k_begin, k_end)          */
/* -------------------------------------------------------------------------- */

/*
 * Computes partial pre-H_N dot product z[o][0..127] over K in [k_begin, k_end) (multiples of 128)
 * using coalesced wave32 dq8 staging and stores each operand's 128 columns directly into dst[o].
 * Each wave owns 2 adjacent N-tiles (32 columns), reusing rotated sh_x quartets across both tiles.
 */
template <uint32_t NOP, uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void exl3_gemv_block_range(const float *xrow,
						      const Exl3Op (&op)[NOP],
						      uint32_t      k_begin,
						      uint32_t      k_end,
						      uint32_t      n0,
						      float        *dst[NOP],
						      uint32_t      tid)
{
	__shared__ float sh_x[NOP][EXL3_HAD];

	const uint32_t wave    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t tk_base = 2u * (lane & 3u);

	Exl3LaneDesc desc[NOP];
#pragma unroll
	for (uint32_t o = 0u; o < NOP; o++)
		desc[o] = exl3_make_lane_desc((HALVES != 0u) ? HALVES : op[o].halves, lane);

	float acc0_lo[NOP], acc0_hi[NOP], acc1_lo[NOP], acc1_hi[NOP];
#pragma unroll
	for (uint32_t o = 0u; o < NOP; o++) {
		acc0_lo[o] = 0.0f;
		acc0_hi[o] = 0.0f;
		acc1_lo[o] = 0.0f;
		acc1_hi[o] = 0.0f;
	}

	for (uint32_t k0 = k_begin; k0 < k_end; k0 += EXL3_HAD) {
#pragma unroll
		for (uint32_t o = 0u; o < NOP; o++) {
			if (wave == o) {
				float v[4];
				exl3_load_rot_input(v, xrow, op[o].suh, op[o].suh_dtype, k0 + 4u * lane);
				wave32_fwht_128(v);
#pragma unroll
				for (uint32_t i = 0u; i < 4u; i++)
					sh_x[o][4u * lane + i] = v[i];
			}
		}
		__syncthreads();

#pragma unroll
		for (uint32_t o = 0u; o < NOP; o++) {
			const uint32_t h   = (HALVES != 0u) ? HALVES : op[o].halves;
			const uint32_t nt0 = op[o].nt_off + (n0 >> 4) + wave * 2u;
			const uint32_t nt1 = nt0 + 1u;
			for (uint32_t kl = 0u; kl < 8u; kl++) {
				const uint32_t kb = kl * 16u + tk_base;
				const float    x0 = sh_x[o][kb + 0u];
				const float    x1 = sh_x[o][kb + 1u];
				const float    x2 = sh_x[o][kb + 8u];
				const float    x3 = sh_x[o][kb + 9u];
				const uint64_t row_tile =
					static_cast<uint64_t>((k0 >> 4) + kl) * op[o].ntn;
				const uint32_t *t0 = op[o].trellis + (row_tile + nt0) * (4u * h);
				const uint32_t *t1 = op[o].trellis + (row_tile + nt1) * (4u * h);
				exl3_dq8_tile_fma<HALVES, CB>(t0, h, op[o].codebook, lane, desc[o],
							      x0, x1, x2, x3, acc0_lo[o], acc0_hi[o]);
				exl3_dq8_tile_fma<HALVES, CB>(t1, h, op[o].codebook, lane, desc[o],
							      x0, x1, x2, x3, acc1_lo[o], acc1_hi[o]);
			}
		}
		if (k0 + EXL3_HAD < k_end)
			__syncthreads();
	}

#pragma unroll
	for (uint32_t o = 0u; o < NOP; o++)
		exl3_dq8_reduce_pair_store(dst[o], wave, lane,
					   acc0_lo[o], acc0_hi[o], acc1_lo[o], acc1_hi[o]);
}

/* -------------------------------------------------------------------------- */
/* WMMA block: 64 token rows x 128 output columns x K on the matrix cores     */
/* -------------------------------------------------------------------------- */

static constexpr uint32_t EXL3_XLD_I8 = 136u; /* 128 int8 K + 8 B pad (8-byte aligned) */

template <uint32_t NOP, bool A8>
union Exl3WmmaLds;

/* FP16 activations/weights (exact default). */
template <uint32_t NOP>
union Exl3WmmaLds<NOP, false> {
	struct {
		gpu_f16 x[NOP][WMMA_BM * EXL3_XLD];
		gpu_f16 w[NOP][WMMA_BN * WMMA_LDS];
	} mma;
	float c[NOP][(WMMA_BM / 2u) * EXL3_HAD];
};
static_assert(sizeof(float) * (WMMA_BM / 2u) * EXL3_HAD == sizeof(gpu_f16) * WMMA_BM * EXL3_XLD,
	      "the FP32 epilogue tile must exactly overlay the rotated activation tile");

#if CINDER_HAS_NATIVE_I8_WMMA
/* Per-32 INT8 activations/weights (lossy, --fast-prefill). */
template <uint32_t NOP>
union Exl3WmmaLds<NOP, true> {
	struct {
		int8_t x_i8[NOP][WMMA_BM * EXL3_XLD_I8];
		float  x_sc[NOP][WMMA_BM * 4u];
		int8_t w_i8[NOP][WMMA_BN * WMMA_I8_LDS];
		float  w_sc[NOP][2u * WMMA_BN];
	} mma;
	float c[NOP][(WMMA_BM / 2u) * EXL3_HAD];
};
#endif

template <bool A8, uint32_t NOP, uint32_t HALVES, uint32_t CB, typename Epi>
__device__ __forceinline__ void exl3_wmma_block(const float *X,
						uint32_t     rows_valid,
						uint32_t     K,
						const Exl3Op (&op)[NOP],
						uint32_t     n0,
						uint32_t     n_valid,
						const Epi   &epi)
{
	__shared__ Exl3WmmaLds<NOP, A8> lds __attribute__((aligned(16)));

	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;
	const uint32_t wm   = wave >> 1;
	const uint32_t wn   = wave & 1u;

	Exl3LaneDesc desc[NOP];
	if constexpr (!A8) {
#pragma unroll
		for (uint32_t o = 0u; o < NOP; o++)
			desc[o] = exl3_make_lane_desc((HALVES != 0u) ? HALVES : op[o].halves, lane);
	}

	f32x8 c[NOP][2][2][2]; /* [operand][column half][fi][fj] */
#pragma unroll
	for (uint32_t o = 0u; o < NOP; o++) {
#pragma unroll
		for (uint32_t h = 0u; h < 2u; h++) {
#pragma unroll
			for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
				for (uint32_t fj = 0u; fj < 2u; fj++)
					c[o][h][fi][fj] = wmma_zero_acc();
			}
		}
	}

	for (uint32_t k0 = 0u; k0 < K; k0 += EXL3_HAD) {
		/* 1. x_rot = H_128 (x . suh) of this K chunk, 16 rows per wave */
#pragma unroll
		for (uint32_t o = 0u; o < NOP; o++) {
			float sv[4];
#pragma unroll
			for (uint32_t i = 0u; i < 4u; i++)
				sv[i] = read_plane_scalar_f32(op[o].suh, op[o].suh_dtype, k0 + 4u * lane + i);
#if CINDER_HAS_NATIVE_I8_WMMA
			if constexpr (A8) {
				/* INT8 staging keeps 16 rows of FWHT/quantize state live next to the accumulators: unrolled it spills. */
#pragma unroll 1
				for (uint32_t rr = 0u; rr < 16u; rr++) {
					const uint32_t row  = wave * 16u + rr;
					float          v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
					if (row < rows_valid) {
						const float4 xv = *reinterpret_cast<const float4 *>(
							X + static_cast<uint64_t>(row) * K + k0 + 4u * lane);
						v[0] = xv.x * sv[0];
						v[1] = xv.y * sv[1];
						v[2] = xv.z * sv[2];
						v[3] = xv.w * sv[3];
						wave32_fwht_128(v);
					}
					/* dynamically quantized per 32-element sub-chunk to signed INT8 */
					const uint32_t ks_lane = lane >> 3;
					const uint32_t kl_lane = lane & 7u;
					float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
					amax = fmaxf(amax, wave32_shfl_xor(amax, 1));
					amax = fmaxf(amax, wave32_shfl_xor(amax, 2));
					amax = fmaxf(amax, wave32_shfl_xor(amax, 4));
					const float sc  = amax * (1.0f / 127.0f);
					const float inv = (amax >= 1.0e-30f) ? (127.0f / amax) : 0.0f;
					if (kl_lane == 0u)
						lds.mma.x_sc[o][row * 4u + ks_lane] = sc;
					int32_t        dummy_sum = 0;
					const uint32_t pk        = f32x4_to_i8_pk_and_sum(v[0], v[1], v[2], v[3], inv, dummy_sum);
					__builtin_memcpy(lds.mma.x_i8[o] + row * EXL3_XLD_I8 + 4u * lane, &pk, sizeof(pk));
				}
			} else
#endif
			{
				for (uint32_t rr = 0u; rr < 16u; rr++) {
					const uint32_t row  = wave * 16u + rr;
					float          v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
					if (row < rows_valid) {
						const float4 xv = *reinterpret_cast<const float4 *>(
							X + static_cast<uint64_t>(row) * K + k0 + 4u * lane);
						v[0] = xv.x * sv[0];
						v[1] = xv.y * sv[1];
						v[2] = xv.z * sv[2];
						v[3] = xv.w * sv[3];
						wave32_fwht_128(v);
					}
					uint16_t hbits[4];
#pragma unroll
					for (uint32_t i = 0u; i < 4u; i++)
						hbits[i] = f32_to_f16_bits(v[i]);
					gpu_memcpy(lds.mma.x[o] + row * EXL3_XLD + 4u * lane, hbits, sizeof(hbits));
				}
			}
		}
		__syncthreads();

		/* 2. Four 32-deep K steps x two 64-column halves */
		for (uint32_t ks = 0u; ks < 4u; ks++) {
			const uint32_t kt = (k0 >> 4) + ks * 2u;
#pragma unroll
			for (uint32_t half = 0u; half < 2u; half++) {
#pragma unroll
				for (uint32_t o = 0u; o < NOP; o++) {
#if CINDER_HAS_NATIVE_I8_WMMA
					if constexpr (A8) {
						/* The descriptor is rebuilt per call (opaque lane) instead of staying live across the K loop. */
						uint32_t lane_o = lane;
						asm volatile("" : "+v"(lane_o));
						const Exl3LaneDesc d = exl3_make_lane_desc(
							(HALVES != 0u) ? HALVES : op[o].halves, lane_o);
						exl3_decode_tile_strip_64_i8<HALVES, CB>(
							lds.mma.w_i8[o], lds.mma.w_sc[o], op[o], d, kt,
							op[o].nt_off + (n0 >> 4) + half * 4u, wave, lane_o);
					} else
#endif
					{
						exl3_decode_tile_strip_64<HALVES, CB>(
							lds.mma.w[o], op[o], desc[o], kt,
							op[o].nt_off + (n0 >> 4) + half * 4u, wave, lane);
					}
				}
				__syncthreads();

#pragma unroll
				for (uint32_t o = 0u; o < NOP; o++) {
#if CINDER_HAS_NATIVE_I8_WMMA
					if constexpr (A8) {
						/* 383 TOPS v_wmma_i32_16x16x16_iu8; each i32 product folds into the f32 accumulators
						 * immediately. The two sub steps run one at a time: interleaving them spills. */
#pragma unroll 1
						for (uint32_t sub = 0u; sub < 2u; sub++) {
							const uint32_t kx = ks * WMMA_BK + sub * 16u;
							const uint32_t kw = sub * 16u;
							const i32x2 b0 = wmma_load_i8_16x16(
								lds.mma.w_i8[o], WMMA_I8_LDS, wn * 32u, kw, lane);
							const i32x2 b1 = wmma_load_i8_16x16(
								lds.mma.w_i8[o], WMMA_I8_LDS, wn * 32u + 16u, kw, lane);
							const uint32_t col_in_frag = wmma_c_col(lane);
							const float    wsc0 = lds.mma.w_sc[o][sub * 64u + wn * 32u + col_in_frag];
							const float    wsc1 = lds.mma.w_sc[o][sub * 64u + wn * 32u + 16u + col_in_frag];
#pragma unroll
							for (uint32_t fi = 0u; fi < 2u; fi++) {
								const i32x2 a = wmma_load_i8_16x16(
									lds.mma.x_i8[o], EXL3_XLD_I8, wm * 32u + fi * 16u, kx, lane);
								float xs[8];
#pragma unroll
								for (uint32_t e = 0u; e < 8u; e++)
									xs[e] = lds.mma.x_sc[o][(wm * 32u + fi * 16u +
												 wmma_c_row(lane, e)) * 4u + ks];
								const i32x8 t0 = wmma_step_i8(a, b0, wmma_zero_acc_i32());
#pragma unroll
								for (uint32_t e = 0u; e < 8u; e++)
									c[o][half][fi][0][e] = fmaf(static_cast<float>(t0[e]), xs[e] * wsc0,
												    c[o][half][fi][0][e]);
								const i32x8 t1 = wmma_step_i8(a, b1, wmma_zero_acc_i32());
#pragma unroll
								for (uint32_t e = 0u; e < 8u; e++)
									c[o][half][fi][1][e] = fmaf(static_cast<float>(t1[e]), xs[e] * wsc1,
												    c[o][half][fi][1][e]);
							}
						}
					} else
#endif
					{
#pragma unroll
						for (uint32_t sub = 0u; sub < 2u; sub++) {
							const uint32_t kx = ks * WMMA_BK + sub * 16u;
							const uint32_t kw = sub * 16u;
							const f16x8    a0 = wmma_load_a_16x16<f16x8>(
                                                                lds.mma.x[o], EXL3_XLD, wm * 32u, kx, lane);
							const f16x8 a1 = wmma_load_a_16x16<f16x8>(
								lds.mma.x[o], EXL3_XLD, wm * 32u + 16u, kx, lane);
							const f16x8 b0 = wmma_load_b_16x16<f16x8>(
								lds.mma.w[o], WMMA_LDS, wn * 32u, kw, lane);
							const f16x8 b1 = wmma_load_b_16x16<f16x8>(
								lds.mma.w[o], WMMA_LDS, wn * 32u + 16u, kw, lane);
							c[o][half][0][0] = wmma_step_f16(a0, b0, c[o][half][0][0]);
							c[o][half][0][1] = wmma_step_f16(a0, b1, c[o][half][0][1]);
							c[o][half][1][0] = wmma_step_f16(a1, b0, c[o][half][1][0]);
							c[o][half][1][1] = wmma_step_f16(a1, b1, c[o][half][1][1]);
						}
					}
				}
				__syncthreads();
			}
		}
	}

	/* 3. Epilogue: two 32-row passes -> H_N in registers -> svh -> caller store */
	float sv[NOP][4];
#pragma unroll
	for (uint32_t o = 0u; o < NOP; o++) {
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t col = n0 + 4u * lane + i;
			sv[o][i]           = (col < n_valid)
						     ? read_plane_scalar_f32(op[o].svh, op[o].svh_dtype,
									     op[o].col_off + col)
						     : 0.0f;
		}
	}

	for (uint32_t pass = 0u; pass < 2u; pass++) {
		if (wm == pass) {
#pragma unroll
			for (uint32_t o = 0u; o < NOP; o++) {
#pragma unroll
				for (uint32_t h = 0u; h < 2u; h++) {
#pragma unroll
					for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
						for (uint32_t fj = 0u; fj < 2u; fj++) {
#pragma unroll
							for (uint32_t e = 0u; e < 8u; e++) {
								const uint32_t col = h * 64u + wn * 32u + fj * 16u +
										     wmma_c_col(lane, e);
								const uint32_t r = fi * 16u + wmma_c_row(lane, e);
								lds.c[o][r * EXL3_HAD + col] = c[o][h][fi][fj][e];
							}
						}
					}
				}
			}
		}
		__syncthreads();

		for (uint32_t rr = 0u; rr < 8u; rr++) {
			const uint32_t row_loc = wave * 8u + rr;
			const uint32_t row     = pass * 32u + row_loc;
			if (row >= rows_valid)
				break;
			float v[NOP][4];
#pragma unroll
			for (uint32_t o = 0u; o < NOP; o++) {
#pragma unroll
				for (uint32_t i = 0u; i < 4u; i++)
					v[o][i] = lds.c[o][row_loc * EXL3_HAD + 4u * lane + i];
				wave32_fwht_128(v[o]);
			}
#pragma unroll
			for (uint32_t i = 0u; i < 4u; i++) {
				const uint32_t col = n0 + 4u * lane + i;
				if (col < n_valid) {
					float y[NOP];
#pragma unroll
					for (uint32_t o = 0u; o < NOP; o++)
						y[o] = v[o][i] * sv[o][i];
					epi(row, col, y);
				}
			}
		}
		__syncthreads();
	}
}

/* -------------------------------------------------------------------------- */
/* Templated kernel implementations                                           */
/* -------------------------------------------------------------------------- */

template <uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void matmul_exl3_gemv_impl(const float   *X,
						      const uint8_t *trellis,
						      const uint8_t *suh,
						      const uint8_t *svh,
						      const float   *bias,
						      float         *Y,
						      uint32_t       n_tokens,
						      uint32_t       K,
						      uint32_t       R,
						      uint32_t       n_pad,
						      uint32_t       halves,
						      uint32_t       codebook,
						      uint32_t       suh_dtype,
						      uint32_t       svh_dtype,
						      uint32_t       has_bias)
{
	__shared__ float sh_z[EXL3_HAD];

	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t t   = blockIdx.y;
	const uint32_t tid = threadIdx.x;
	if (n0 >= n_pad || t >= n_tokens)
		return;

	const Exl3Op op[1] = {exl3_make_op(trellis, suh, svh, 0ull, 0ull, 0ull, 0ull, n_pad,
					   (HALVES != 0u) ? HALVES : halves,
					   (CB < EXL3_CB_GENERIC) ? CB : codebook,
					   suh_dtype, svh_dtype, 0u, 0u)};
	float *dst[1] = {sh_z};
	exl3_gemv_block_range<1u, HALVES, CB>(X + static_cast<uint64_t>(t) * K, op, 0u, K, n0, dst, tid);

	exl3_fwht_128_lds(sh_z, tid);
	const uint32_t col = n0 + tid;
	if (col < R) {
		float y = sh_z[tid] * read_plane_scalar_f32(svh, svh_dtype, col);
		if (has_bias != 0u)
			y += bias[col];
		Y[static_cast<uint64_t>(t) * R + col] = y;
	}
}

template <uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void matmul_exl3_gemv_splitk_impl(const float   *X,
							     const uint8_t *trellis,
							     const uint8_t *suh,
							     float         *partial,
							     uint32_t       n_tokens,
							     uint32_t       K,
							     uint32_t       n_pad,
							     uint32_t       halves,
							     uint32_t       codebook,
							     uint32_t       suh_dtype,
							     uint32_t       split_k)
{
	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t t   = blockIdx.y;
	const uint32_t sk  = blockIdx.z;
	const uint32_t tid = threadIdx.x;
	if (n0 >= n_pad || t >= n_tokens || sk >= split_k)
		return;

	const uint32_t k_chunks = K >> 7;
	const uint32_t c_begin  = (sk * k_chunks) / split_k;
	const uint32_t c_end    = ((sk + 1u) * k_chunks) / split_k;

	const Exl3Op op[1] = {exl3_make_op(trellis, suh, nullptr, 0ull, 0ull, 0ull, 0ull, n_pad,
					   (HALVES != 0u) ? HALVES : halves,
					   (CB < EXL3_CB_GENERIC) ? CB : codebook,
					   suh_dtype, PLANE_F32, 0u, 0u)};
	float *out_p = partial + (static_cast<uint64_t>(t) * split_k + sk) * n_pad + n0;
	float *dst[1] = {out_p};
	exl3_gemv_block_range<1u, HALVES, CB>(X + static_cast<uint64_t>(t) * K, op,
					      c_begin * EXL3_HAD, c_end * EXL3_HAD, n0, dst, tid);
}

template <uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void matmul_exl3_gate_up_swiglu_impl(const float   *X,
								const uint8_t *g_trellis,
								const uint8_t *g_suh,
								const uint8_t *g_svh,
								const uint8_t *u_trellis,
								const uint8_t *u_suh,
								const uint8_t *u_svh,
								float         *Y,
								uint32_t       n_tokens,
								uint32_t       K,
								uint32_t       R,
								uint32_t       n_pad,
								uint32_t       g_halves,
								uint32_t       g_codebook,
								uint32_t       g_suh_dtype,
								uint32_t       g_svh_dtype,
								uint32_t       u_halves,
								uint32_t       u_codebook,
								uint32_t       u_suh_dtype,
								uint32_t       u_svh_dtype)
{
	__shared__ float sh_z[2][EXL3_HAD];

	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t t   = blockIdx.y;
	const uint32_t tid = threadIdx.x;
	if (n0 >= n_pad || t >= n_tokens)
		return;

	const Exl3Op op[2] = {
		exl3_make_op(g_trellis, g_suh, g_svh, 0ull, 0ull, 0ull, 0ull, n_pad,
			     (HALVES != 0u) ? HALVES : g_halves,
			     (CB < EXL3_CB_GENERIC) ? CB : g_codebook,
			     g_suh_dtype, g_svh_dtype, 0u, 0u),
		exl3_make_op(u_trellis, u_suh, u_svh, 0ull, 0ull, 0ull, 0ull, n_pad,
			     (HALVES != 0u) ? HALVES : u_halves,
			     (CB < EXL3_CB_GENERIC) ? CB : u_codebook,
			     u_suh_dtype, u_svh_dtype, 0u, 0u)};
	float *dst[2] = {sh_z[0], sh_z[1]};
	exl3_gemv_block_range<2u, HALVES, CB>(X + static_cast<uint64_t>(t) * K, op, 0u, K, n0, dst, tid);

	exl3_fwht_128_lds_pair(sh_z[0], sh_z[1], tid);
	const uint32_t col = n0 + tid;
	if (col < R) {
		const float g = sh_z[0][tid] * read_plane_scalar_f32(op[0].svh, op[0].svh_dtype, col);
		const float u = sh_z[1][tid] * read_plane_scalar_f32(op[1].svh, op[1].svh_dtype, col);
		Y[static_cast<uint64_t>(t) * R + col] = silu_f32(g) * u;
	}
}

template <uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void matmul_exl3_gate_up_splitk_impl(const float   *X,
								const uint8_t *g_trellis,
								const uint8_t *g_suh,
								const uint8_t *u_trellis,
								const uint8_t *u_suh,
								float         *partial,
								uint32_t       n_tokens,
								uint32_t       K,
								uint32_t       n_pad,
								uint32_t       g_halves,
								uint32_t       g_codebook,
								uint32_t       g_suh_dtype,
								uint32_t       u_halves,
								uint32_t       u_codebook,
								uint32_t       u_suh_dtype,
								uint32_t       split_k)
{
	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t t   = blockIdx.y;
	const uint32_t sk  = blockIdx.z;
	const uint32_t tid = threadIdx.x;
	if (n0 >= n_pad || t >= n_tokens || sk >= split_k)
		return;

	const uint32_t k_chunks = K >> 7;
	const uint32_t c_begin  = (sk * k_chunks) / split_k;
	const uint32_t c_end    = ((sk + 1u) * k_chunks) / split_k;

	const Exl3Op op[2] = {
		exl3_make_op(g_trellis, g_suh, nullptr, 0ull, 0ull, 0ull, 0ull, n_pad,
			     (HALVES != 0u) ? HALVES : g_halves,
			     (CB < EXL3_CB_GENERIC) ? CB : g_codebook,
			     g_suh_dtype, PLANE_F32, 0u, 0u),
		exl3_make_op(u_trellis, u_suh, nullptr, 0ull, 0ull, 0ull, 0ull, n_pad,
			     (HALVES != 0u) ? HALVES : u_halves,
			     (CB < EXL3_CB_GENERIC) ? CB : u_codebook,
			     u_suh_dtype, PLANE_F32, 0u, 0u)};
	const uint64_t slot_base = (static_cast<uint64_t>(t) * split_k + sk) * 2ull * n_pad + n0;
	float         *dst[2]    = {partial + slot_base, partial + slot_base + n_pad};
	exl3_gemv_block_range<2u, HALVES, CB>(X + static_cast<uint64_t>(t) * K, op,
					      c_begin * EXL3_HAD, c_end * EXL3_HAD, n0, dst, tid);
}

template <bool A8, uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void matmul_exl3_wmma_impl(const float   *X,
						      const uint8_t *trellis,
						      const uint8_t *suh,
						      const uint8_t *svh,
						      const float   *bias,
						      float         *Y,
						      uint32_t       n_tokens,
						      uint32_t       K,
						      uint32_t       R,
						      uint32_t       n_pad,
						      uint32_t       halves,
						      uint32_t       codebook,
						      uint32_t       suh_dtype,
						      uint32_t       svh_dtype,
						      uint32_t       has_bias)
{
	const uint32_t n0 = blockIdx.x * EXL3_HAD;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= n_pad || m0 >= n_tokens)
		return;
	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;

	const Exl3Op op[1] = {exl3_make_op(trellis, suh, svh, 0ull, 0ull, 0ull, 0ull, n_pad,
					   (HALVES != 0u) ? HALVES : halves,
					   (CB < EXL3_CB_GENERIC) ? CB : codebook,
					   suh_dtype, svh_dtype, 0u, 0u)};
	exl3_wmma_block<A8, 1u, HALVES, CB>(X + static_cast<uint64_t>(m0) * K, rows_valid, K, op, n0, R,
					[&](uint32_t row, uint32_t col, const float (&y)[1]) {
						const float bv = (has_bias != 0u) ? bias[col] : 0.0f;
						Y[static_cast<uint64_t>(m0 + row) * R + col] = y[0] + bv;
					});
}

template <uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void moe_gate_up_swiglu_exl3_impl(const float   *X,
							     const uint8_t *g_trellis,
							     const uint8_t *g_suh,
							     const uint8_t *g_svh,
							     const uint8_t *u_trellis,
							     const uint8_t *u_suh,
							     const uint8_t *u_svh,
							     const int32_t *expert_ids,
							     float         *moe_act,
							     uint32_t       n_tokens,
							     uint32_t       d_model,
							     uint32_t       d_ff_exp,
							     uint32_t       top_k,
							     uint32_t       exp_start,
							     uint32_t       exp_end,
							     uint32_t       fused_gate_up,
							     uint32_t       g_n_pad,
							     uint32_t       g_halves,
							     uint32_t       g_codebook,
							     uint32_t       g_suh_dtype,
							     uint32_t       g_svh_dtype,
							     uint32_t       u_n_pad,
							     uint32_t       u_halves,
							     uint32_t       u_codebook,
							     uint32_t       u_suh_dtype,
							     uint32_t       u_svh_dtype,
							     uint64_t       g_trellis_stride,
							     uint64_t       g_suh_stride,
							     uint64_t       g_svh_stride,
							     uint64_t       u_trellis_stride,
							     uint64_t       u_suh_stride,
							     uint64_t       u_svh_stride)
{
	__shared__ float sh_z[2][EXL3_HAD];

	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t tk  = blockIdx.y;
	const uint32_t tid = threadIdx.x;
	if (n0 >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint64_t le       = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
	const uint32_t t        = tk / top_k;
	const uint32_t u_nt_off = (fused_gate_up != 0u) ? (d_ff_exp >> 4) : 0u;
	const uint32_t u_colo   = (fused_gate_up != 0u) ? d_ff_exp : 0u;

	const Exl3Op op[2] = {
		exl3_make_op(g_trellis, g_suh, g_svh, le, g_trellis_stride, g_suh_stride, g_svh_stride, g_n_pad,
			     (HALVES != 0u) ? HALVES : g_halves,
			     (CB < EXL3_CB_GENERIC) ? CB : g_codebook,
			     g_suh_dtype, g_svh_dtype, 0u, 0u),
		exl3_make_op(u_trellis, u_suh, u_svh, le, u_trellis_stride, u_suh_stride, u_svh_stride, u_n_pad,
			     (HALVES != 0u) ? HALVES : u_halves,
			     (CB < EXL3_CB_GENERIC) ? CB : u_codebook,
			     u_suh_dtype, u_svh_dtype, u_nt_off, u_colo)};
	float *dst[2] = {sh_z[0], sh_z[1]};
	exl3_gemv_block_range<2u, HALVES, CB>(X + static_cast<uint64_t>(t) * d_model, op,
					      0u, d_model, n0, dst, tid);

	exl3_fwht_128_lds_pair(sh_z[0], sh_z[1], tid);
	const uint32_t col = n0 + tid;
	if (col < d_ff_exp) {
		const float g = sh_z[0][tid] * read_plane_scalar_f32(op[0].svh, op[0].svh_dtype, op[0].col_off + col);
		const float u = sh_z[1][tid] * read_plane_scalar_f32(op[1].svh, op[1].svh_dtype, op[1].col_off + col);
		moe_act[static_cast<uint64_t>(tk) * d_ff_exp + col] = silu_f32(g) * u;
	}
}

template <uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void moe_gate_up_exl3_partial_impl(const float   *X,
							      const uint8_t *g_trellis,
							      const uint8_t *g_suh,
							      const uint8_t *u_trellis,
							      const uint8_t *u_suh,
							      const int32_t *expert_ids,
							      float         *partial,
							      uint32_t       n_tokens,
							      uint32_t       d_model,
							      uint32_t       d_ff_exp,
							      uint32_t       top_k,
							      uint32_t       exp_start,
							      uint32_t       exp_end,
							      uint32_t       fused_gate_up,
							      uint32_t       g_n_pad,
							      uint32_t       g_halves,
							      uint32_t       g_codebook,
							      uint32_t       g_suh_dtype,
							      uint32_t       u_n_pad,
							      uint32_t       u_halves,
							      uint32_t       u_codebook,
							      uint32_t       u_suh_dtype,
							      uint32_t       split_k,
							      uint64_t       g_trellis_stride,
							      uint64_t       g_suh_stride,
							      uint64_t       u_trellis_stride,
							      uint64_t       u_suh_stride)
{
	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t tk  = blockIdx.y;
	const uint32_t sk  = blockIdx.z;
	const uint32_t tid = threadIdx.x;
	if (n0 >= d_ff_exp || tk >= n_tokens * top_k || sk >= split_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint64_t le       = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
	const uint32_t t        = tk / top_k;
	const uint32_t u_nt_off = (fused_gate_up != 0u) ? (d_ff_exp >> 4) : 0u;
	const uint32_t u_colo   = (fused_gate_up != 0u) ? d_ff_exp : 0u;
	const uint32_t out_pad  = ((d_ff_exp + EXL3_HAD - 1u) / EXL3_HAD) * EXL3_HAD;
	const uint32_t k_chunks = d_model >> 7;
	const uint32_t c_begin  = (sk * k_chunks) / split_k;
	const uint32_t c_end    = ((sk + 1u) * k_chunks) / split_k;

	const Exl3Op op[2] = {
		exl3_make_op(g_trellis, g_suh, nullptr, le, g_trellis_stride, g_suh_stride, 0ull, g_n_pad,
			     (HALVES != 0u) ? HALVES : g_halves,
			     (CB < EXL3_CB_GENERIC) ? CB : g_codebook,
			     g_suh_dtype, PLANE_F32, 0u, 0u),
		exl3_make_op(u_trellis, u_suh, nullptr, le, u_trellis_stride, u_suh_stride, 0ull, u_n_pad,
			     (HALVES != 0u) ? HALVES : u_halves,
			     (CB < EXL3_CB_GENERIC) ? CB : u_codebook,
			     u_suh_dtype, PLANE_F32, u_nt_off, u_colo)};
	const uint64_t slot_base = (static_cast<uint64_t>(tk) * split_k + sk) * 2ull * out_pad + n0;
	float         *dst[2]    = {partial + slot_base, partial + slot_base + out_pad};
	exl3_gemv_block_range<2u, HALVES, CB>(X + static_cast<uint64_t>(t) * d_model, op,
					      c_begin * EXL3_HAD, c_end * EXL3_HAD, n0, dst, tid);
}

template <uint32_t HALVES, uint32_t CB>
__device__ __forceinline__ void moe_down_exl3_partial_impl(const float   *moe_act,
							   const uint8_t *d_trellis,
							   const uint8_t *d_suh,
							   const int32_t *expert_ids,
							   float         *partial,
							   uint32_t       n_tokens,
							   uint32_t       d_ff_exp,
							   uint32_t       top_k,
							   uint32_t       exp_start,
							   uint32_t       exp_end,
							   uint32_t       n_pad,
							   uint32_t       halves,
							   uint32_t       codebook,
							   uint32_t       suh_dtype,
							   uint32_t       split_k,
							   uint64_t       trellis_stride,
							   uint64_t       suh_stride)
{
	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t tk  = blockIdx.y;
	const uint32_t sk  = blockIdx.z;
	const uint32_t tid = threadIdx.x;
	if (n0 >= n_pad || tk >= n_tokens * top_k || sk >= split_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint64_t le       = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
	const uint32_t k_chunks = d_ff_exp >> 7;
	const uint32_t c_begin  = (sk * k_chunks) / split_k;
	const uint32_t c_end    = ((sk + 1u) * k_chunks) / split_k;

	const Exl3Op op[1] = {exl3_make_op(d_trellis, d_suh, nullptr, le, trellis_stride, suh_stride, 0ull, n_pad,
					   (HALVES != 0u) ? HALVES : halves,
					   (CB < EXL3_CB_GENERIC) ? CB : codebook,
					   suh_dtype, PLANE_F32, 0u, 0u)};
	float *out_p  = partial + (static_cast<uint64_t>(tk) * split_k + sk) * n_pad + n0;
	float *dst[1] = {out_p};
	exl3_gemv_block_range<1u, HALVES, CB>(moe_act + static_cast<uint64_t>(tk) * d_ff_exp, op,
					      c_begin * EXL3_HAD, c_end * EXL3_HAD, n0, dst, tid);
}

/* -------------------------------------------------------------------------- */
/* Reduction kernels (1 wave32 per 128-column block: zero barriers, zero LDS) */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(32) void matmul_exl3_splitk_reduce(
	const float   *partial,
	const uint8_t *svh,
	const float   *bias,
	float         *Y,
	uint32_t       n_tokens,
	uint32_t       R,
	uint32_t       n_pad,
	uint32_t       svh_dtype,
	uint32_t       has_bias,
	uint32_t       split_k)
{
	const uint32_t n0   = blockIdx.x * EXL3_HAD;
	const uint32_t t    = blockIdx.y;
	const uint32_t lane = threadIdx.x;
	if (n0 >= n_pad || t >= n_tokens)
		return;

	float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	for (uint32_t sk = 0u; sk < split_k; sk++) {
		const float4 p = *reinterpret_cast<const float4 *>(
			partial + (static_cast<uint64_t>(t) * split_k + sk) * n_pad + n0 + 4u * lane);
		v[0] += p.x;
		v[1] += p.y;
		v[2] += p.z;
		v[3] += p.w;
	}
	wave32_fwht_128(v);

#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t col = n0 + 4u * lane + i;
		if (col < R) {
			float y = v[i] * read_plane_scalar_f32(svh, svh_dtype, col);
			if (has_bias != 0u)
				y += bias[col];
			Y[static_cast<uint64_t>(t) * R + col] = y;
		}
	}
}

extern "C" __global__ __launch_bounds__(32) void matmul_exl3_gate_up_reduce_swiglu(
	const float   *partial,
	const uint8_t *g_svh,
	const uint8_t *u_svh,
	float         *Y,
	uint32_t       n_tokens,
	uint32_t       R,
	uint32_t       n_pad,
	uint32_t       g_svh_dtype,
	uint32_t       u_svh_dtype,
	uint32_t       split_k)
{
	const uint32_t n0   = blockIdx.x * EXL3_HAD;
	const uint32_t t    = blockIdx.y;
	const uint32_t lane = threadIdx.x;
	if (n0 >= n_pad || t >= n_tokens)
		return;

	float vg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	float vu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	for (uint32_t sk = 0u; sk < split_k; sk++) {
		const uint64_t base = (static_cast<uint64_t>(t) * split_k + sk) * 2ull * n_pad + n0 + 4u * lane;
		const float4   pg   = *reinterpret_cast<const float4 *>(partial + base);
		const float4   pu   = *reinterpret_cast<const float4 *>(partial + base + n_pad);
		vg[0] += pg.x;
		vg[1] += pg.y;
		vg[2] += pg.z;
		vg[3] += pg.w;
		vu[0] += pu.x;
		vu[1] += pu.y;
		vu[2] += pu.z;
		vu[3] += pu.w;
	}
	wave32_fwht_128(vg);
	wave32_fwht_128(vu);

#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t col = n0 + 4u * lane + i;
		if (col < R) {
			const float g = vg[i] * read_plane_scalar_f32(g_svh, g_svh_dtype, col);
			const float u = vu[i] * read_plane_scalar_f32(u_svh, u_svh_dtype, col);
			Y[static_cast<uint64_t>(t) * R + col] = silu_f32(g) * u;
		}
	}
}

extern "C" __global__ __launch_bounds__(32) void moe_gate_up_exl3_reduce_swiglu(
	const float   *partial,
	const uint8_t *g_svh,
	const uint8_t *u_svh,
	const int32_t *expert_ids,
	float         *moe_act,
	uint32_t       n_tokens,
	uint32_t       d_ff_exp,
	uint32_t       top_k,
	uint32_t       exp_start,
	uint32_t       exp_end,
	uint32_t       fused_gate_up,
	uint32_t       g_svh_dtype,
	uint32_t       u_svh_dtype,
	uint32_t       split_k,
	uint64_t       g_svh_stride,
	uint64_t       u_svh_stride)
{
	const uint32_t n0   = blockIdx.x * EXL3_HAD;
	const uint32_t tk   = blockIdx.y;
	const uint32_t lane = threadIdx.x;
	if (n0 >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint64_t le      = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
	const uint32_t out_pad = ((d_ff_exp + EXL3_HAD - 1u) / EXL3_HAD) * EXL3_HAD;
	const uint32_t u_colo  = (fused_gate_up != 0u) ? d_ff_exp : 0u;

	float vg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	float vu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	for (uint32_t sk = 0u; sk < split_k; sk++) {
		const uint64_t base = (static_cast<uint64_t>(tk) * split_k + sk) * 2ull * out_pad + n0 + 4u * lane;
		const float4   pg   = *reinterpret_cast<const float4 *>(partial + base);
		const float4   pu   = *reinterpret_cast<const float4 *>(partial + base + out_pad);
		vg[0] += pg.x;
		vg[1] += pg.y;
		vg[2] += pg.z;
		vg[3] += pg.w;
		vu[0] += pu.x;
		vu[1] += pu.y;
		vu[2] += pu.z;
		vu[3] += pu.w;
	}
	wave32_fwht_128(vg);
	wave32_fwht_128(vu);

	const uint8_t *g_svh_e = g_svh + le * g_svh_stride;
	const uint8_t *u_svh_e = u_svh + le * u_svh_stride;
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t col = n0 + 4u * lane + i;
		if (col < d_ff_exp) {
			const float g = vg[i] * read_plane_scalar_f32(g_svh_e, g_svh_dtype, col);
			const float u = vu[i] * read_plane_scalar_f32(u_svh_e, u_svh_dtype, u_colo + col);
			moe_act[static_cast<uint64_t>(tk) * d_ff_exp + col] = silu_f32(g) * u;
		}
	}
}

extern "C" __global__ __launch_bounds__(32) void moe_down_exl3_reduce(
	const float   *partial,
	const uint8_t *d_svh,
	const int32_t *expert_ids,
	const float   *expert_weights,
	float         *out,
	uint32_t       n_tokens,
	uint32_t       d_model,
	uint32_t       top_k,
	uint32_t       exp_start,
	uint32_t       exp_end,
	uint32_t       n_pad,
	uint32_t       svh_dtype,
	uint32_t       split_k,
	uint64_t       svh_stride)
{
	const uint32_t n0   = blockIdx.x * EXL3_HAD;
	const uint32_t t    = blockIdx.y;
	const uint32_t lane = threadIdx.x;
	if (n0 >= d_model || t >= n_tokens)
		return;

	float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	for (uint32_t s = 0u; s < top_k; s++) {
		const uint64_t tk  = static_cast<uint64_t>(t) * top_k + s;
		const int32_t  eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue;
		const uint64_t le = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);

		float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
		for (uint32_t sk = 0u; sk < split_k; sk++) {
			const float4 p = *reinterpret_cast<const float4 *>(
				partial + (tk * split_k + sk) * n_pad + n0 + 4u * lane);
			v[0] += p.x;
			v[1] += p.y;
			v[2] += p.z;
			v[3] += p.w;
		}
		wave32_fwht_128(v);

		const uint8_t *svh_e = d_svh + le * svh_stride;
		const float    w     = expert_weights[tk];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t col = n0 + 4u * lane + i;
			const float    yv  = v[i] * read_plane_scalar_f32(svh_e, svh_dtype, col);
			acc[i]             = fmaf(yv, w, acc[i]);
		}
	}
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t col = n0 + 4u * lane + i;
		if (col < d_model)
			out[static_cast<uint64_t>(t) * d_model + col] = acc[i];
	}
}

/* -------------------------------------------------------------------------- */
/* Single-pass MoE down fallback & grouped MoE WMMA kernels                   */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_down_weighted_reduce_exl3(
	const float   *moe_act,
	const uint8_t *d_trellis,
	const uint8_t *d_suh,
	const uint8_t *d_svh,
	const int32_t *expert_ids,
	const float   *expert_weights,
	float         *out,
	uint32_t       n_tokens,
	uint32_t       d_model,
	uint32_t       d_ff_exp,
	uint32_t       top_k,
	uint32_t       exp_start,
	uint32_t       exp_end,
	uint32_t       n_pad,
	uint32_t       halves,
	uint32_t       codebook,
	uint32_t       suh_dtype,
	uint32_t       svh_dtype,
	uint64_t       trellis_stride,
	uint64_t       suh_stride,
	uint64_t       svh_stride)
{
	__shared__ float sh_z[EXL3_HAD];

	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t t   = blockIdx.y;
	const uint32_t tid = threadIdx.x;
	if (n0 >= d_model || t >= n_tokens)
		return;

	const uint32_t col = n0 + tid;
	float          acc = 0.0f;
	for (uint32_t s = 0u; s < top_k; s++) {
		const uint64_t tk  = static_cast<uint64_t>(t) * top_k + s;
		const int32_t  eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue;
		const uint64_t le = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);

		const Exl3Op op[1] = {exl3_make_op(d_trellis, d_suh, d_svh, le, trellis_stride, suh_stride,
						   svh_stride, n_pad, halves, codebook, suh_dtype, svh_dtype, 0u,
						   0u)};
		float *dst[1] = {sh_z};
		exl3_gemv_block_range<1u, 0u, EXL3_CB_GENERIC>(moe_act + tk * d_ff_exp, op, 0u, d_ff_exp, n0, dst,
							       tid);

		exl3_fwht_128_lds(sh_z, tid);
		const float y = sh_z[tid] * read_plane_scalar_f32(op[0].svh, svh_dtype, col);
		acc           = fmaf(y, expert_weights[tk], acc);
	}
	if (col < d_model)
		out[static_cast<uint64_t>(t) * d_model + col] = acc;
}

template <bool A8>
__device__ __forceinline__ void moe_grouped_gate_up_swiglu_exl3_wmma_impl(
	const float      *sorted_x,
	const uint8_t    *g_trellis,
	const uint8_t    *g_suh,
	const uint8_t    *g_svh,
	const uint8_t    *u_trellis,
	const uint8_t    *u_suh,
	const uint8_t    *u_svh,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *sorted_act,
	uint32_t          d_model,
	uint32_t          d_ff_exp,
	uint32_t          fused_gate_up,
	uint32_t          g_n_pad,
	uint32_t          g_halves,
	uint32_t          g_codebook,
	uint32_t          g_suh_dtype,
	uint32_t          g_svh_dtype,
	uint32_t          u_n_pad,
	uint32_t          u_halves,
	uint32_t          u_codebook,
	uint32_t          u_suh_dtype,
	uint32_t          u_svh_dtype,
	uint64_t          g_trellis_stride,
	uint64_t          g_suh_stride,
	uint64_t          g_svh_stride,
	uint64_t          u_trellis_stride,
	uint64_t          u_suh_stride,
	uint64_t          u_svh_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * EXL3_HAD;
	if (n0 >= d_ff_exp)
		return;

	const uint64_t le       = static_cast<uint64_t>(tile.local_exp);
	const uint32_t u_nt_off = (fused_gate_up != 0u) ? (d_ff_exp >> 4) : 0u;
	const uint32_t u_colo   = (fused_gate_up != 0u) ? d_ff_exp : 0u;

	const Exl3Op op[2] = {
		exl3_make_op(g_trellis, g_suh, g_svh, le, g_trellis_stride, g_suh_stride, g_svh_stride, g_n_pad,
			     g_halves, g_codebook, g_suh_dtype, g_svh_dtype, 0u, 0u),
		exl3_make_op(u_trellis, u_suh, u_svh, le, u_trellis_stride, u_suh_stride, u_svh_stride, u_n_pad,
			     u_halves, u_codebook, u_suh_dtype, u_svh_dtype, u_nt_off, u_colo)};
	float *const act = sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp;
	exl3_wmma_block<A8, 2u, 0u, EXL3_CB_GENERIC>(
		sorted_x + static_cast<uint64_t>(tile.m_start) * d_model, tile.m_len, d_model, op, n0, d_ff_exp,
		[&](uint32_t row, uint32_t col, const float (&y)[2]) {
			act[static_cast<uint64_t>(row) * d_ff_exp + col] = silu_f32(y[0]) * y[1];
		});
}

template <bool A8>
__device__ __forceinline__ void moe_grouped_down_exl3_wmma_impl(
	const float      *sorted_act,
	const uint8_t    *d_trellis,
	const uint8_t    *d_suh,
	const uint8_t    *d_svh,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *sorted_out,
	uint32_t          d_ff_exp,
	uint32_t          d_model,
	uint32_t          n_pad,
	uint32_t          halves,
	uint32_t          codebook,
	uint32_t          suh_dtype,
	uint32_t          svh_dtype,
	uint64_t          trellis_stride,
	uint64_t          suh_stride,
	uint64_t          svh_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * EXL3_HAD;
	if (n0 >= d_model)
		return;

	const Exl3Op op[1] = {exl3_make_op(d_trellis, d_suh, d_svh, static_cast<uint64_t>(tile.local_exp),
					   trellis_stride, suh_stride, svh_stride, n_pad, halves, codebook,
					   suh_dtype, svh_dtype, 0u, 0u)};
	float *const out = sorted_out + static_cast<uint64_t>(tile.m_start) * d_model;
	exl3_wmma_block<A8, 1u, 0u, EXL3_CB_GENERIC>(
		sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp, tile.m_len, d_ff_exp, op, n0, d_model,
		[&](uint32_t row, uint32_t col, const float (&y)[1]) {
			out[static_cast<uint64_t>(row) * d_model + col] = y[0];
		});
}

/*
 * L3-pinned deterministic fixed-point int32/int64 device-local atomic EXL3 MoE down projection.
 * Accumulates weighted expert outputs directly into hipMalloc GDDR6/L3 acc_vram[tok, col] via
 * __HIP_MEMORY_SCOPE_AGENT, avoiding the sorted_out GDDR6 write/read round-trip. FP16 activations only: the
 * accumulating path needs n_tokens <= 32, below the --fast-prefill threshold, so there is no `_a8` variant.
 */
__device__ __forceinline__ void moe_grouped_down_exl3_wmma_acc_i32_impl(
	const float      *sorted_act,
	const uint8_t    *d_trellis,
	const uint8_t    *d_suh,
	const uint8_t    *d_svh,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	const uint32_t   *sorted_tok_idx,
	const float      *sorted_weights,
	int32_t          *acc_vram,
	HipMoeOvfEntry   *ovf_log,
	uint32_t         *ovf_count,
	uint32_t          d_ff_exp,
	uint32_t          d_model,
	uint32_t          top_k,
	uint32_t          n_pad,
	uint32_t          halves,
	uint32_t          codebook,
	uint32_t          suh_dtype,
	uint32_t          svh_dtype,
	uint64_t          trellis_stride,
	uint64_t          suh_stride,
	uint64_t          svh_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * EXL3_HAD;
	if (n0 >= d_model)
		return;

	/* Row -> (token, weight) staged in LDS so the epilogue holds no extra SGPR pointers across the K loop. */
	__shared__ uint32_t sh_tok[WMMA_BM];
	__shared__ float    sh_wt[WMMA_BM];
	if (threadIdx.x < WMMA_BM) {
		const bool in_tile  = threadIdx.x < tile.m_len;
		sh_tok[threadIdx.x] = in_tile ? sorted_tok_idx[tile.m_start + threadIdx.x] : 0u;
		sh_wt[threadIdx.x]  = in_tile ? sorted_weights[tile.m_start + threadIdx.x] : 0.0f;
	}
	const float  fast_lim = hip_moe_fast_lim(top_k);
	const Exl3Op op[1]    = {exl3_make_op(d_trellis, d_suh, d_svh, static_cast<uint64_t>(tile.local_exp),
					      trellis_stride, suh_stride, svh_stride, n_pad, halves, codebook,
					      suh_dtype, svh_dtype, 0u, 0u)};
	exl3_wmma_block<false, 1u, 0u, EXL3_CB_GENERIC>(
		sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp, tile.m_len, d_ff_exp, op, n0, d_model,
		[&](uint32_t row, uint32_t col, const float (&y)[1]) {
			const uint32_t tok = sh_tok[row];
			const float    wt  = sh_wt[row];
			hip_moe_acc_add_i32_agent(acc_vram, ovf_log, ovf_count,
						  tok * d_model + col, y[0] * wt, fast_lim);
		});
}

/* SFX "" = FP16 activations (exact default); "_a8" = per-32 INT8 activations (--fast-prefill). */
#define DEFINE_EXL3_GROUPED_MOE_KERNELS(SFX, A8)                                                              \
extern "C" __global__ __launch_bounds__(128) void moe_grouped_gate_up_swiglu_exl3_wmma##SFX(                  \
	const float *sorted_x, const uint8_t *g_trellis, const uint8_t *g_suh, const uint8_t *g_svh,          \
	const uint8_t *u_trellis, const uint8_t *u_suh, const uint8_t *u_svh, const HipMoeTile *tile_map,     \
	const uint32_t *tile_count, float *sorted_act, uint32_t d_model, uint32_t d_ff_exp,                   \
	uint32_t fused_gate_up, uint32_t g_n_pad, uint32_t g_halves, uint32_t g_codebook,                     \
	uint32_t g_suh_dtype, uint32_t g_svh_dtype, uint32_t u_n_pad, uint32_t u_halves,                      \
	uint32_t u_codebook, uint32_t u_suh_dtype, uint32_t u_svh_dtype, uint64_t g_trellis_stride,           \
	uint64_t g_suh_stride, uint64_t g_svh_stride, uint64_t u_trellis_stride, uint64_t u_suh_stride,       \
	uint64_t u_svh_stride)                                                                                \
{                                                                                                             \
	moe_grouped_gate_up_swiglu_exl3_wmma_impl<A8>(                                                        \
		sorted_x, g_trellis, g_suh, g_svh, u_trellis, u_suh, u_svh, tile_map, tile_count, sorted_act,  \
		d_model, d_ff_exp, fused_gate_up, g_n_pad, g_halves, g_codebook, g_suh_dtype, g_svh_dtype,     \
		u_n_pad, u_halves, u_codebook, u_suh_dtype, u_svh_dtype, g_trellis_stride, g_suh_stride,       \
		g_svh_stride, u_trellis_stride, u_suh_stride, u_svh_stride);                                   \
}                                                                                                             \
                                                                                                              \
extern "C" __global__ __launch_bounds__(128) void moe_grouped_down_exl3_wmma##SFX(                            \
	const float *sorted_act, const uint8_t *d_trellis, const uint8_t *d_suh, const uint8_t *d_svh,        \
	const HipMoeTile *tile_map, const uint32_t *tile_count, float *sorted_out, uint32_t d_ff_exp,         \
	uint32_t d_model, uint32_t n_pad, uint32_t halves, uint32_t codebook, uint32_t suh_dtype,             \
	uint32_t svh_dtype, uint64_t trellis_stride, uint64_t suh_stride, uint64_t svh_stride)                \
{                                                                                                             \
	moe_grouped_down_exl3_wmma_impl<A8>(sorted_act, d_trellis, d_suh, d_svh, tile_map, tile_count,        \
					    sorted_out, d_ff_exp, d_model, n_pad, halves, codebook,           \
					    suh_dtype, svh_dtype, trellis_stride, suh_stride, svh_stride);    \
}
DEFINE_EXL3_GROUPED_MOE_KERNELS(,    false)
#if CINDER_HAS_NATIVE_I8_WMMA
DEFINE_EXL3_GROUPED_MOE_KERNELS(_a8, true)
#endif

#undef DEFINE_EXL3_GROUPED_MOE_KERNELS

extern "C" __global__ __launch_bounds__(128) void moe_grouped_down_exl3_wmma_acc_i32(
	const float *sorted_act, const uint8_t *d_trellis, const uint8_t *d_suh, const uint8_t *d_svh,
	const HipMoeTile *tile_map, const uint32_t *tile_count, const uint32_t *sorted_tok_idx,
	const float *sorted_weights, int32_t *acc_vram, HipMoeOvfEntry *ovf_log, uint32_t *ovf_count,
	uint32_t d_ff_exp, uint32_t d_model, uint32_t top_k, uint32_t n_pad, uint32_t halves,
	uint32_t codebook, uint32_t suh_dtype, uint32_t svh_dtype, uint64_t trellis_stride,
	uint64_t suh_stride, uint64_t svh_stride)
{
	moe_grouped_down_exl3_wmma_acc_i32_impl(
		sorted_act, d_trellis, d_suh, d_svh, tile_map, tile_count, sorted_tok_idx, sorted_weights,
		acc_vram, ovf_log, ovf_count, d_ff_exp, d_model, top_k, n_pad, halves, codebook, suh_dtype,
		svh_dtype, trellis_stride, suh_stride, svh_stride);
}

/* -------------------------------------------------------------------------- */
/* Generic + hot-combo specialized entry points                               */
/* -------------------------------------------------------------------------- */

#define DEFINE_EXL3_KERNEL_FAMILY(SFX, H, CB)                                                                 \
extern "C" __global__ __launch_bounds__(128) void matmul_exl3_gemv##SFX(                                      \
	const float *X, const uint8_t *trellis, const uint8_t *suh, const uint8_t *svh, const float *bias,    \
	float *Y, uint32_t n_tokens, uint32_t K, uint32_t R, uint32_t n_pad, uint32_t halves,                 \
	uint32_t codebook, uint32_t suh_dtype, uint32_t svh_dtype, uint32_t has_bias)                         \
{                                                                                                             \
	matmul_exl3_gemv_impl<H, CB>(X, trellis, suh, svh, bias, Y, n_tokens, K, R, n_pad, halves, codebook,  \
				     suh_dtype, svh_dtype, has_bias);                                         \
}                                                                                                             \
                                                                                                              \
extern "C" __global__ __launch_bounds__(128) void matmul_exl3_gemv_splitk##SFX(                               \
	const float *X, const uint8_t *trellis, const uint8_t *suh, float *partial, uint32_t n_tokens,        \
	uint32_t K, uint32_t n_pad, uint32_t halves, uint32_t codebook, uint32_t suh_dtype, uint32_t split_k) \
{                                                                                                             \
	matmul_exl3_gemv_splitk_impl<H, CB>(X, trellis, suh, partial, n_tokens, K, n_pad, halves, codebook,   \
					    suh_dtype, split_k);                                              \
}                                                                                                             \
                                                                                                              \
extern "C" __global__ __launch_bounds__(128) void matmul_exl3_wmma##SFX(                                      \
	const float *X, const uint8_t *trellis, const uint8_t *suh, const uint8_t *svh, const float *bias,    \
	float *Y, uint32_t n_tokens, uint32_t K, uint32_t R, uint32_t n_pad, uint32_t halves,                 \
	uint32_t codebook, uint32_t suh_dtype, uint32_t svh_dtype, uint32_t has_bias)                         \
{                                                                                                             \
	matmul_exl3_wmma_impl<false, H, CB>(X, trellis, suh, svh, bias, Y, n_tokens, K, R, n_pad, halves,     \
					    codebook, suh_dtype, svh_dtype, has_bias);                        \
}                                                                                                             \
                                                                                                              \
extern "C" __global__ __launch_bounds__(128) void moe_gate_up_swiglu_exl3##SFX(                               \
	const float *X, const uint8_t *g_trellis, const uint8_t *g_suh, const uint8_t *g_svh,                 \
	const uint8_t *u_trellis, const uint8_t *u_suh, const uint8_t *u_svh, const int32_t *expert_ids,      \
	float *moe_act, uint32_t n_tokens, uint32_t d_model, uint32_t d_ff_exp, uint32_t top_k,               \
	uint32_t exp_start, uint32_t exp_end, uint32_t fused_gate_up, uint32_t g_n_pad, uint32_t g_halves,    \
	uint32_t g_codebook, uint32_t g_suh_dtype, uint32_t g_svh_dtype, uint32_t u_n_pad, uint32_t u_halves, \
	uint32_t u_codebook, uint32_t u_suh_dtype, uint32_t u_svh_dtype, uint64_t g_trellis_stride,           \
	uint64_t g_suh_stride, uint64_t g_svh_stride, uint64_t u_trellis_stride, uint64_t u_suh_stride,       \
	uint64_t u_svh_stride)                                                                                \
{                                                                                                             \
	moe_gate_up_swiglu_exl3_impl<H, CB>(X, g_trellis, g_suh, g_svh, u_trellis, u_suh, u_svh, expert_ids,  \
					    moe_act, n_tokens, d_model, d_ff_exp, top_k, exp_start, exp_end,  \
					    fused_gate_up, g_n_pad, g_halves, g_codebook, g_suh_dtype,        \
					    g_svh_dtype, u_n_pad, u_halves, u_codebook, u_suh_dtype,          \
					    u_svh_dtype, g_trellis_stride, g_suh_stride, g_svh_stride,        \
					    u_trellis_stride, u_suh_stride, u_svh_stride);                    \
}                                                                                                             \
                                                                                                              \
extern "C" __global__ __launch_bounds__(128) void moe_gate_up_exl3_partial##SFX(                              \
	const float *X, const uint8_t *g_trellis, const uint8_t *g_suh, const uint8_t *u_trellis,             \
	const uint8_t *u_suh, const int32_t *expert_ids, float *partial, uint32_t n_tokens, uint32_t d_model, \
	uint32_t d_ff_exp, uint32_t top_k, uint32_t exp_start, uint32_t exp_end, uint32_t fused_gate_up,      \
	uint32_t g_n_pad, uint32_t g_halves, uint32_t g_codebook, uint32_t g_suh_dtype, uint32_t u_n_pad,     \
	uint32_t u_halves, uint32_t u_codebook, uint32_t u_suh_dtype, uint32_t split_k,                       \
	uint64_t g_trellis_stride, uint64_t g_suh_stride, uint64_t u_trellis_stride, uint64_t u_suh_stride)   \
{                                                                                                             \
	moe_gate_up_exl3_partial_impl<H, CB>(X, g_trellis, g_suh, u_trellis, u_suh, expert_ids, partial,      \
					     n_tokens, d_model, d_ff_exp, top_k, exp_start, exp_end,          \
					     fused_gate_up, g_n_pad, g_halves, g_codebook, g_suh_dtype,       \
					     u_n_pad, u_halves, u_codebook, u_suh_dtype, split_k,             \
					     g_trellis_stride, g_suh_stride, u_trellis_stride, u_suh_stride); \
}                                                                                                             \
                                                                                                              \
extern "C" __global__ __launch_bounds__(128) void matmul_exl3_gate_up_swiglu##SFX(                            \
	const float *X, const uint8_t *g_trellis, const uint8_t *g_suh, const uint8_t *g_svh,                 \
	const uint8_t *u_trellis, const uint8_t *u_suh, const uint8_t *u_svh, float *Y, uint32_t n_tokens,    \
	uint32_t K, uint32_t R, uint32_t n_pad, uint32_t g_halves, uint32_t g_codebook, uint32_t g_suh_dtype, \
	uint32_t g_svh_dtype, uint32_t u_halves, uint32_t u_codebook, uint32_t u_suh_dtype,                   \
	uint32_t u_svh_dtype)                                                                                 \
{                                                                                                             \
	matmul_exl3_gate_up_swiglu_impl<H, CB>(X, g_trellis, g_suh, g_svh, u_trellis, u_suh, u_svh, Y,        \
					       n_tokens, K, R, n_pad, g_halves, g_codebook, g_suh_dtype,      \
					       g_svh_dtype, u_halves, u_codebook, u_suh_dtype, u_svh_dtype);  \
}                                                                                                             \
                                                                                                              \
extern "C" __global__ __launch_bounds__(128) void matmul_exl3_gate_up_splitk##SFX(                            \
	const float *X, const uint8_t *g_trellis, const uint8_t *g_suh, const uint8_t *u_trellis,             \
	const uint8_t *u_suh, float *partial, uint32_t n_tokens, uint32_t K, uint32_t n_pad,                  \
	uint32_t g_halves, uint32_t g_codebook, uint32_t g_suh_dtype, uint32_t u_halves, uint32_t u_codebook, \
	uint32_t u_suh_dtype, uint32_t split_k)                                                               \
{                                                                                                             \
	matmul_exl3_gate_up_splitk_impl<H, CB>(X, g_trellis, g_suh, u_trellis, u_suh, partial, n_tokens, K,   \
					       n_pad, g_halves, g_codebook, g_suh_dtype, u_halves,            \
					       u_codebook, u_suh_dtype, split_k);                             \
}                                                                                                             \
                                                                                                              \
extern "C" __global__ __launch_bounds__(128) void moe_down_exl3_partial##SFX(                                 \
	const float *moe_act, const uint8_t *d_trellis, const uint8_t *d_suh, const int32_t *expert_ids,      \
	float *partial, uint32_t n_tokens, uint32_t d_ff_exp, uint32_t top_k, uint32_t exp_start,             \
	uint32_t exp_end, uint32_t n_pad, uint32_t halves, uint32_t codebook, uint32_t suh_dtype,             \
	uint32_t split_k, uint64_t trellis_stride, uint64_t suh_stride)                                       \
{                                                                                                             \
	moe_down_exl3_partial_impl<H, CB>(moe_act, d_trellis, d_suh, expert_ids, partial, n_tokens, d_ff_exp, \
					  top_k, exp_start, exp_end, n_pad, halves, codebook, suh_dtype,      \
					  split_k, trellis_stride, suh_stride);                               \
}

/* Generic runtime-parameterized fallback + 5 hot production (halves, codebook) combos */
DEFINE_EXL3_KERNEL_FAMILY(,          0u, EXL3_CB_GENERIC)
DEFINE_EXL3_KERNEL_FAMILY(_h8_mcg,   8u, EXL3_CB_MCG)
DEFINE_EXL3_KERNEL_FAMILY(_h6_mcg,   6u, EXL3_CB_MCG)
DEFINE_EXL3_KERNEL_FAMILY(_h5_mul1,  5u, EXL3_CB_MUL1)
DEFINE_EXL3_KERNEL_FAMILY(_h4_mcg,   4u, EXL3_CB_MCG)
DEFINE_EXL3_KERNEL_FAMILY(_h12_mcg, 12u, EXL3_CB_MCG)
#undef DEFINE_EXL3_KERNEL_FAMILY

#if CINDER_HAS_NATIVE_I8_WMMA
/* Generic per-32 INT8-activation dense prefill (lossy, --fast-prefill); no hot-combo variants. */
extern "C" __global__ __launch_bounds__(128) void matmul_exl3_wmma_a8(
	const float *X, const uint8_t *trellis, const uint8_t *suh, const uint8_t *svh, const float *bias,
	float *Y, uint32_t n_tokens, uint32_t K, uint32_t R, uint32_t n_pad, uint32_t halves,
	uint32_t codebook, uint32_t suh_dtype, uint32_t svh_dtype, uint32_t has_bias)
{
	matmul_exl3_wmma_impl<true, 0u, EXL3_CB_GENERIC>(X, trellis, suh, svh, bias, Y, n_tokens, K, R, n_pad,
							 halves, codebook, suh_dtype, svh_dtype, has_bias);
}
#endif

#endif /* CINDER_QUANT_EXL3_HIP */
