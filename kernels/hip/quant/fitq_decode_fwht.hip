/*
 * Cinder: kernels/hip/quant/fitq_decode_fwht.hip
 *
 * Shared power-of-2 Sylvester Hadamard (FWHT) rotation helpers for FITQ
 * HIP 7 dense and MoE kernels (uses hip_common.hip wave32_shfl_xor).
 */
#ifndef CINDER_FITQ_DECODE_FWHT_HIP
#define CINDER_FITQ_DECODE_FWHT_HIP

#include "hip/core/hip_common.hip"

__device__ __forceinline__ float fitq_sign_bit(const uint32_t *bits, uint32_t idx)
{
	return ((bits[idx >> 5] >> (idx & 31u)) & 1u) ? -1.0f : 1.0f;
}

/*
 * In-register orthonormal Sylvester FWHT over 128 elements split across one wave32
 * (lane holds elements 4*lane + {0..3}), for any power-of-2 block size blk in {2, 4, 8, 16, 32, 64, 128}.
 * When blk < 128, transforms 128/blk independent sub-blocks simultaneously. Zero barriers, zero LDS.
 */
__device__ __forceinline__ void fitq_wave32_fwht_4(float (&v)[4], uint32_t blk, uint32_t lane)
{
	if (blk <= 1u)
		return;
	{
		const float a0 = v[0] + v[1], b0 = v[0] - v[1];
		const float a1 = v[2] + v[3], b1 = v[2] - v[3];
		v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b1;
	}
	if (blk >= 4u) {
		const float a0 = v[0] + v[2], b0 = v[0] - v[2];
		const float a1 = v[1] + v[3], b1 = v[1] - v[3];
		v[0] = a0; v[2] = b0; v[1] = a1; v[3] = b1;
	}
#pragma unroll
	for (int mask = 1; mask <= 16; mask <<= 1) {
		if (blk > static_cast<uint32_t>(mask << 2)) {
			const bool hi = (lane & static_cast<uint32_t>(mask)) != 0u;
#pragma unroll
			for (int i = 0; i < 4; i++) {
				const float peer = wave32_shfl_xor(v[i], mask);
				v[i] = hi ? (peer - v[i]) : (v[i] + peer);
			}
		}
	}
	const float inv = rsqrtf(static_cast<float>(blk));
#pragma unroll
	for (int i = 0; i < 4; i++)
		v[i] *= inv;
}

/* Unscaled 128-point in-register Sylvester FWHT (stages 0..6) for blk >= 256 pre-pass. */
__device__ __forceinline__ void fitq_wave32_fwht_128_unscaled(float (&v)[4], uint32_t lane)
{
	const float a0 = v[0] + v[1], b0 = v[0] - v[1];
	const float a1 = v[2] + v[3], b1 = v[2] - v[3];
	v[0] = a0 + a1;
	v[2] = a0 - a1;
	v[1] = b0 + b1;
	v[3] = b0 - b1;
#pragma unroll
	for (int mask = 1; mask <= 16; mask <<= 1) {
		const bool hi = (lane & static_cast<uint32_t>(mask)) != 0u;
#pragma unroll
		for (int i = 0; i < 4; i++) {
			const float peer = wave32_shfl_xor(v[i], mask);
			v[i] = hi ? (peer - v[i]) : (v[i] + peer);
		}
	}
}

/*
 * Large Sylvester FWHT (blk power of 2 in 256..4096) with sign_in load, in-register 128-point
 * stages 0..6, upper stages 7..(log2(blk)-2) in dynamic sh[0..blk-1], and final stage fused
 * with 1/sqrt(blk) scaling writing straight to orow[b0..b0+blk-1].
 */
__device__ __forceinline__ void fitq_lds_fwht_large_store(
	float          *sh,
	const float    *xrow,
	const uint32_t *sign_in,
	float          *orow,
	uint32_t        b0,
	uint32_t        blk,
	uint32_t        has_sign_in,
	uint32_t        tid,
	uint32_t        tg_size)
{
	const uint32_t n_waves  = tg_size >> 5;
	const uint32_t sg       = tid >> 5;
	const uint32_t lane     = tid & 31u;
	const uint32_t n_chunks = blk >> 7;
	for (uint32_t c = sg; c < n_chunks; c += n_waves) {
		const uint32_t base = (c << 7) + (lane << 2);
		float          v[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t k = b0 + base + i;
			float          x = xrow[k];
			if (has_sign_in != 0u)
				x *= fitq_sign_bit(sign_in, k);
			v[i] = x;
		}
		fitq_wave32_fwht_128_unscaled(v, lane);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++)
			sh[base + i] = v[i];
	}

	const uint32_t half_blk = blk >> 1;
	uint32_t       stage    = 7u;
	for (uint32_t h = 128u; h < half_blk; h <<= 1, stage++) {
		__syncthreads();
		const uint32_t mask = h - 1u;
		for (uint32_t p = tid; p < half_blk; p += tg_size) {
			const uint32_t grp = p >> stage;
			const uint32_t j   = p & mask;
			const uint32_t i0  = (grp << (stage + 1u)) | j;
			const uint32_t i1  = i0 | h;
			const float    a   = sh[i0];
			const float    b   = sh[i1];
			sh[i0] = a + b;
			sh[i1] = a - b;
		}
	}
	__syncthreads();
	const float inv = rsqrtf(static_cast<float>(blk));
	for (uint32_t i = tid; i < half_blk; i += tg_size) {
		const float a = sh[i];
		const float b = sh[i + half_blk];
		orow[b0 + i]            = (a + b) * inv;
		orow[b0 + i + half_blk] = (a - b) * inv;
	}
}

/* In-register 128-element sign_in + FWHT store for rot_in <= 128 (zero barriers). */
__device__ __forceinline__ void fitq_wave32_rot_in_chunk128(
	const float    *xrow,
	const uint32_t *sign_in,
	float          *orow,
	uint32_t        b0,
	uint32_t        K,
	uint32_t        rot_in,
	uint32_t        has_sign_in,
	uint32_t        lane)
{
	float v[4];
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t k = b0 + (lane << 2) + i;
		float          x = (k < K) ? xrow[k] : 0.0f;
		if (k < K && has_sign_in != 0u)
			x *= fitq_sign_bit(sign_in, k);
		v[i] = x;
	}
	fitq_wave32_fwht_4(v, rot_in, lane);
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t k = b0 + (lane << 2) + i;
		if (k < K)
			orow[k] = v[i];
	}
}


__device__ __forceinline__ void fitq_wave32_rot_out_128(
	float          (&v)[4],
	const uint32_t *out_signs,
	uint32_t        row_base,
	uint32_t        total_rows,
	uint32_t        rot_out,
	uint32_t        lane)
{
	if (rot_out <= 1u)
		return;
	fitq_wave32_fwht_4(v, rot_out, lane);
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t r = row_base + (lane << 2) + i;
		if (r < total_rows)
			v[i] *= fitq_sign_bit(out_signs, r);
	}
}

/* -------------------------------------------------------------------------- */
/* 7a. High-occupancy MoE gate+up raw GEMV -> raw_out[local_tk, 2 * R]        */
/*     Grid: ((2 * R) / 16, n_tokens * top_k, 1), Block: (32 or 128, 1, 1)    */
/* -------------------------------------------------------------------------- */

#endif /* CINDER_FITQ_DECODE_FWHT_HIP */
