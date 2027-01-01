/*
 * Cinder: kernels/metal/quant/fitq_decode_fwht.metal
 *
 * Shared power-of-2 Sylvester Hadamard (FWHT) rotation helpers for FITQ
 * Metal 3.1 dense and MoE kernels.
 */
#ifndef CINDER_ENGINE_FITQ_DECODE_FWHT_METAL
#define CINDER_ENGINE_FITQ_DECODE_FWHT_METAL

inline float fitq_sign_bit(device const uint *bits, uint idx)
{
	return ((bits[idx >> 5] >> (idx & 31u)) & 1u) ? -1.0f : 1.0f;
}

/*
 * In-register orthonormal Sylvester FWHT over 128 elements split across one 32-lane simdgroup
 * (lane holds elements 4*lane + {0..3}), for any power-of-2 block size blk in {2, 4, 8, 16, 32, 64, 128}.
 * When blk < 128, transforms 128/blk independent sub-blocks simultaneously. Zero barriers, zero TG memory.
 */
inline void fitq_simd_fwht_4(thread float (&v)[4], uint blk, uint lane)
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
	for (uint mask = 1u; mask <= 16u; mask <<= 1) {
		if (blk > (mask << 2)) {
			const bool hi = (lane & mask) != 0u;
			#pragma unroll
			for (uint i = 0u; i < 4u; i++) {
				const float peer = simd_shuffle_xor(v[i], ushort(mask));
				v[i] = hi ? (peer - v[i]) : (v[i] + peer);
			}
		}
	}
	const float inv = rsqrt(float(blk));
	#pragma unroll
	for (uint i = 0u; i < 4u; i++)
		v[i] *= inv;
}

/* Unscaled 128-point in-register Sylvester FWHT (stages 0..6) for blk >= 256 pre-pass. */
inline void fitq_simd_fwht_128_unscaled(thread float (&v)[4], uint lane)
{
	const float a0 = v[0] + v[1], b0 = v[0] - v[1];
	const float a1 = v[2] + v[3], b1 = v[2] - v[3];
	v[0] = a0 + a1;
	v[2] = a0 - a1;
	v[1] = b0 + b1;
	v[3] = b0 - b1;
	#pragma unroll
	for (uint mask = 1u; mask <= 16u; mask <<= 1) {
		const bool hi = (lane & mask) != 0u;
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const float peer = simd_shuffle_xor(v[i], ushort(mask));
			v[i] = hi ? (peer - v[i]) : (v[i] + peer);
		}
	}
}

/*
 * Large Sylvester FWHT (blk power of 2 in 256..4096) with sign_in load, in-register 128-point
 * stages 0..6, upper stages 7..(log2(blk)-2) in dynamic sh[0..blk-1], and final stage fused
 * with 1/sqrt(blk) scaling writing straight to orow[b0..b0+blk-1].
 */
inline void fitq_tg_fwht_large_store(threadgroup float  *sh,
				     device const float *xrow,
				     device const uint  *sign_in,
				     device float       *orow,
				     uint                b0,
				     uint                blk,
				     uint                has_sign_in,
				     uint                tid,
				     uint                tg_size)
{
	const uint n_waves  = tg_size >> 5;
	const uint sg       = tid >> 5;
	const uint lane     = tid & 31u;
	const uint n_chunks = blk >> 7;
	for (uint c = sg; c < n_chunks; c += n_waves) {
		const uint base = (c << 7) + (lane << 2);
		float v[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint k = b0 + base + i;
			float x = xrow[k];
			if (has_sign_in != 0u)
				x *= fitq_sign_bit(sign_in, k);
			v[i] = x;
		}
		fitq_simd_fwht_128_unscaled(v, lane);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++)
			sh[base + i] = v[i];
	}

	const uint half_blk = blk >> 1;
	uint stage = 7u;
	for (uint h = 128u; h < half_blk; h <<= 1, stage++) {
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const uint mask = h - 1u;
		for (uint p = tid; p < half_blk; p += tg_size) {
			const uint grp = p >> stage;
			const uint j   = p & mask;
			const uint i0  = (grp << (stage + 1u)) | j;
			const uint i1  = i0 | h;
			const float a  = sh[i0];
			const float b  = sh[i1];
			sh[i0] = a + b;
			sh[i1] = a - b;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float inv = rsqrt(float(blk));
	for (uint i = tid; i < half_blk; i += tg_size) {
		const float a = sh[i];
		const float b = sh[i + half_blk];
		orow[b0 + i]            = (a + b) * inv;
		orow[b0 + i + half_blk] = (a - b) * inv;
	}
}

/* In-register 128-element sign_in + FWHT store for rot_in <= 128 (zero barriers). */
inline void fitq_simd_rot_in_128(device const float *xrow,
				 device const uint  *sign_in,
				 device float       *orow,
				 uint                b0,
				 uint                K,
				 uint                rot_in,
				 uint                has_sign_in,
				 uint                lane)
{
	float v[4];
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint k = b0 + (lane << 2) + i;
		float x = (k < K) ? xrow[k] : 0.0f;
		if (k < K && has_sign_in != 0u)
			x *= fitq_sign_bit(sign_in, k);
		v[i] = x;
	}
	fitq_simd_fwht_4(v, rot_in, lane);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint k = b0 + (lane << 2) + i;
		if (k < K)
			orow[k] = v[i];
	}
}


/* In-register had_{rot_out} + out_signs on 4 elements per lane (128 elements/simdgroup). */
inline void fitq_simd_rot_out_128(thread float (&v)[4],
				  device const uint *out_signs,
				  uint               row_base,
				  uint               total_rows,
				  uint               rot_out,
				  uint               lane)
{
	if (rot_out <= 1u)
		return;
	fitq_simd_fwht_4(v, rot_out, lane);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint r = row_base + (lane << 2) + i;
		if (r < total_rows)
			v[i] *= fitq_sign_bit(out_signs, r);
	}
}

/* -------------------------------------------------------------------------- */
/* 7a. High-occupancy MoE gate+up raw GEMV -> raw_out[local_tk, 2 * R]        */
/*     Grid: ((2 * R) / 16, n_tokens * top_k, 1), Threads: (32 or 128, 1, 1)  */
/* -------------------------------------------------------------------------- */

#endif /* CINDER_ENGINE_FITQ_DECODE_FWHT_METAL */
