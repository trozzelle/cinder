/*
 * Cinder: engine/kernels/quant_ggml.metal
 *
 * Pure 1-plane GGML block Metal 4 MSL kernels for 12 GGML types:
 *   F32 (0), F16 (1), Q4_0 (2), Q5_0 (6), Q5_1 (7), Q8_0 (8),
 *   Q4_K (12), Q5_K (13), Q6_K (14), IQ4_NL (20), BF16 (30), NVFP4 (40)
 */
#ifndef CINDER_ENGINE_QUANT_GGML_METAL
#define CINDER_ENGINE_QUANT_GGML_METAL

/* -------------------------------------------------------------------------- */
/* Cooperative [64 x 32] weight tile loader (matrix-core GEMM B operand)       */
/*                                                                            */
/* 128 threads fill sh_B[64][LD]: thread t owns weight row n = t >> 1 and the  */
/* 16 k-elements [16 * (t & 1), +16) of the BK = 32 step starting at k0. Rows  */
/* >= n_valid and elements k >= K are zero filled. The same loader feeds the   */
/* Metal 3.1 simdgroup_matrix kernels (_mma, LD = 36) and the Metal 4 MPP      */
/* kernels (_mpp, LD = 32); the Metal 4 companion library defines              */
/* CINDER_METAL4_COMPANION so only this loader is pulled in, not the scalar    */
/* and simdgroup_matrix kernels below.                                         */
/*                                                                            */
/* Block types (Q4_0 .. IQ4_NL, K-quants) always have K a multiple of their    */
/* block size, so a BK = 32 step never straddles a block; plain F32 / F16 /    */
/* BF16 rows may have any K and are bounds checked per element.                */
/* -------------------------------------------------------------------------- */

template <uint QTYPE>
inline void ggml_decode16(device const uchar *wr,
			  uint                k0,
			  uint                h,
			  uint                K,
			  thread float (&v)[16]);

template <>
inline void ggml_decode16<GGML_F32>(device const uchar *wr, uint k0, uint h, uint K, thread float (&v)[16])
{
	device const float *wf = (device const float *)wr;
	const uint kb = k0 + h * 16u;
	#pragma unroll
	for (uint t = 0u; t < 16u; t++)
		v[t] = (kb + t < K) ? wf[kb + t] : 0.0f;
}

template <>
inline void ggml_decode16<GGML_F16>(device const uchar *wr, uint k0, uint h, uint K, thread float (&v)[16])
{
	device const half *wh = (device const half *)wr;
	const uint kb = k0 + h * 16u;
	#pragma unroll
	for (uint t = 0u; t < 16u; t++)
		v[t] = (kb + t < K) ? float(wh[kb + t]) : 0.0f;
}

template <>
inline void ggml_decode16<GGML_BF16>(device const uchar *wr, uint k0, uint h, uint K, thread float (&v)[16])
{
	device const ushort *wb = (device const ushort *)wr;
	const uint kb = k0 + h * 16u;
	#pragma unroll
	for (uint t = 0u; t < 16u; t++)
		v[t] = (kb + t < K) ? as_type<float>(uint(wb[kb + t]) << 16) : 0.0f;
}

template <>
inline void ggml_decode16<GGML_Q4_0>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 5) * 18ul;
	const float d = float(*(device const half *)blk);
	device const ushort *qs = (device const ushort *)(blk + 2u);
	const uint sh = h * 4u;
	#pragma unroll
	for (uint i = 0u; i < 8u; i++) {
		const uint q16 = uint(qs[i]);
		v[2u * i]      = d * float(int((q16 >> sh) & 0x0Fu) - 8);
		v[2u * i + 1u] = d * float(int((q16 >> (8u + sh)) & 0x0Fu) - 8);
	}
}

template <>
inline void ggml_decode16<GGML_IQ4_NL>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 5) * 18ul;
	const float d = float(*(device const half *)blk);
	device const ushort *qs = (device const ushort *)(blk + 2u);
	const uint sh = h * 4u;
	#pragma unroll
	for (uint i = 0u; i < 8u; i++) {
		const uint q16 = uint(qs[i]);
		v[2u * i]      = d * float(int(kvalues_iq4nl[(q16 >> sh) & 0x0Fu]));
		v[2u * i + 1u] = d * float(int(kvalues_iq4nl[(q16 >> (8u + sh)) & 0x0Fu]));
	}
}

template <>
inline void ggml_decode16<GGML_Q5_0>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 5) * 22ul;
	const float d = float(*(device const half *)blk);
	device const ushort *qhp = (device const ushort *)(blk + 2u);
	const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
	device const ushort *qs = (device const ushort *)(blk + 6u);
	const uint sh = h * 4u;
	const uint hb = h * 16u;
	#pragma unroll
	for (uint i = 0u; i < 8u; i++) {
		const uint q16 = uint(qs[i]);
		const uint x0  = ((q16 >> sh) & 0x0Fu) | (((qh >> (hb + 2u * i)) & 1u) << 4);
		const uint x1  = ((q16 >> (8u + sh)) & 0x0Fu) | (((qh >> (hb + 2u * i + 1u)) & 1u) << 4);
		v[2u * i]      = d * float(int(x0) - 16);
		v[2u * i + 1u] = d * float(int(x1) - 16);
	}
}

template <>
inline void ggml_decode16<GGML_Q5_1>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 5) * 24ul;
	const half2 dm = *(device const half2 *)blk;
	const float d  = float(dm.x);
	const float m  = float(dm.y);
	const uint qh  = *(device const uint *)(blk + 4u);
	device const ushort *qs = (device const ushort *)(blk + 8u);
	const uint sh = h * 4u;
	const uint hb = h * 16u;
	#pragma unroll
	for (uint i = 0u; i < 8u; i++) {
		const uint q16 = uint(qs[i]);
		const uint x0  = ((q16 >> sh) & 0x0Fu) | (((qh >> (hb + 2u * i)) & 1u) << 4);
		const uint x1  = ((q16 >> (8u + sh)) & 0x0Fu) | (((qh >> (hb + 2u * i + 1u)) & 1u) << 4);
		v[2u * i]      = fma(d, float(x0), m);
		v[2u * i + 1u] = fma(d, float(x1), m);
	}
}

template <>
inline void ggml_decode16<GGML_Q8_0>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 5) * 34ul;
	const float d = float(*(device const half *)blk);
	device const ushort *qs = (device const ushort *)(blk + 2u + h * 16u);
	#pragma unroll
	for (uint i = 0u; i < 8u; i++) {
		const uint q16 = uint(qs[i]);
		v[2u * i]      = d * float(int(as_type<char>(uchar(q16 & 0xFFu))));
		v[2u * i + 1u] = d * float(int(as_type<char>(uchar(q16 >> 8))));
	}
}

/*
 * NVFP4: 64-element blocks of 36 bytes = 4 UE4M3 sub-block scales + 32 nibble bytes. In
 * sub-block s, byte s * 8 + j holds elements s * 16 + j (low nibble) and s * 16 + j + 8
 * (high nibble). The 32-element step at k0 covers sub-blocks ((k0 & 63) >> 4) + {0, 1}.
 */
template <>
inline void ggml_decode16<GGML_NVFP4>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 6) * 36ul;
	const uint s = ((k0 & 63u) >> 4) + h;
	const float d = ue4m3_to_f32(uint(blk[s]));
	device const uint *qs = (device const uint *)(blk + 4u + s * 8u);
	#pragma unroll
	for (uint i = 0u; i < 2u; i++) {
		const uint q = qs[i];
		#pragma unroll
		for (uint c = 0u; c < 4u; c++) {
			const uint byte = q >> (8u * c);
			v[i * 4u + c]      = d * float(kvalues_nvfp4[byte & 0xFu]);
			v[8u + i * 4u + c] = d * float(kvalues_nvfp4[(byte >> 4) & 0xFu]);
		}
	}
}

/* The 32-element step at k0 inside a 256-element K-quant super-block is sub-block sb = (k0 >> 5) & 7. */
template <>
inline void ggml_decode16<GGML_Q4_K>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 8) * 144ul;
	const uint sb = (k0 >> 5) & 7u;
	const uint j  = sb >> 1;
	const uint hi = (sb & 1u) * 4u;
	const half2 dm = *(device const half2 *)blk;
	uchar sc = 0, mn = 0;
	get_scale_min_k4(sb, blk + 4u, sc, mn);
	const float d1  = float(dm.x) * float(sc);
	const float min1 = float(dm.y) * float(mn);
	device const uint *qs = (device const uint *)(blk + 16u + j * 32u + h * 16u);
	#pragma unroll
	for (uint t = 0u; t < 16u; t++) {
		const uint q = (qs[t >> 2] >> ((t & 3u) * 8u + hi)) & 0x0Fu;
		v[t] = d1 * float(q) - min1;
	}
}

template <>
inline void ggml_decode16<GGML_Q5_K>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 8) * 176ul;
	const uint sb = (k0 >> 5) & 7u;
	const uint j  = sb >> 1;
	const uint hi = (sb & 1u) * 4u;
	const half2 dm = *(device const half2 *)blk;
	uchar sc = 0, mn = 0;
	get_scale_min_k4(sb, blk + 4u, sc, mn);
	const float d1  = float(dm.x) * float(sc);
	const float min1 = float(dm.y) * float(mn);
	device const uint *qh = (device const uint *)(blk + 16u + h * 16u);
	device const uint *qs = (device const uint *)(blk + 48u + j * 32u + h * 16u);
	#pragma unroll
	for (uint t = 0u; t < 16u; t++) {
		const uint sh = (t & 3u) * 8u;
		const uint q  = ((qs[t >> 2] >> (sh + hi)) & 0x0Fu) + (((qh[t >> 2] >> (sh + sb)) & 1u) << 4);
		v[t] = d1 * float(q) - min1;
	}
}

template <>
inline void ggml_decode16<GGML_Q6_K>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 8) * 210ul;
	const uint c  = (k0 >> 5) & 7u;
	const uint n  = c >> 2;
	const uint qd = c & 3u;
	const float d = float(*(device const half *)(blk + 208u));
	device const char *scp = (device const char *)(blk + 192u + n * 8u);
	const float dsc = d * float(scp[h + 2u * qd]);
	device const ushort *ql = (device const ushort *)(blk + n * 64u + (qd & 1u) * 32u + h * 16u);
	device const ushort *qh = (device const ushort *)(blk + 128u + n * 32u + h * 16u);
	const uint ql_sh = (qd >> 1) * 4u;
	const uint qh_sh = qd * 2u;
	#pragma unroll
	for (uint i = 0u; i < 8u; i++) {
		const uint l16 = uint(ql[i]);
		const uint h16 = uint(qh[i]);
		const uint q0 = ((l16 >> ql_sh) & 0x0Fu) | (((h16 >> qh_sh) & 3u) << 4);
		const uint q1 = ((l16 >> (8u + ql_sh)) & 0x0Fu) | (((h16 >> (8u + qh_sh)) & 3u) << 4);
		v[2u * i]      = dsc * float(int(q0) - 32);
		v[2u * i + 1u] = dsc * float(int(q1) - 32);
	}
}

template <uint QTYPE, typename T_TILE, uint LD>
inline void ggml_load_b_tile(threadgroup T_TILE *sh_B,
			     device const uchar *W,
			     uint                row_bytes,
			     uint                n_valid,
			     uint                k0,
			     uint                K,
			     uint                tid)
{
	const uint n = tid >> 1;
	const uint h = tid & 1u;
	float v[16];
	if (n < n_valid) {
		ggml_decode16<QTYPE>(W + ulong(n) * ulong(row_bytes), k0, h, K, v);
	} else {
		#pragma unroll
		for (uint t = 0u; t < 16u; t++)
			v[t] = 0.0f;
	}
	threadgroup T_TILE *dst = sh_B + n * LD + h * 16u;
	#pragma unroll
	for (uint t = 0u; t < 16u; t++)
		dst[t] = T_TILE(v[t]);
}

#ifndef CINDER_METAL4_COMPANION

/* -------------------------------------------------------------------------- */
/* Vectorized simdgroup dot-product primitives (32 lanes -> scalar sum)       */
/* Reused identically by single-token decode matmul AND MoE routed experts!   */
/* -------------------------------------------------------------------------- */

template <uint QTYPE>
inline float dot_quant_row_simd(device const float *x,
				device const uchar *wr,
				uint K,
				uint lane);

template <>
inline float dot_quant_row_simd<GGML_F32>(device const float *x,
					  device const uchar *wr,
					  uint K,
					  uint lane)
{
	device const float *wf = (device const float *)wr;
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint K4 = K >> 2;
		device const float4 *x4 = (device const float4 *)x;
		device const float4 *w4 = (device const float4 *)wf;
		float4 acc = float4(0.0f);
		for (uint i = lane; i < K4; i += 32u)
			acc = fma(x4[i], w4[i], acc);
		sum = (acc.x + acc.y) + (acc.z + acc.w);
	} else {
		for (uint i = lane; i < K; i += 32u)
			sum = fma(x[i], wf[i], sum);
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_F16>(device const float *x,
					  device const uchar *wr,
					  uint K,
					  uint lane)
{
	device const half *wh = (device const half *)wr;
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint K4 = K >> 2;
		device const float4 *x4 = (device const float4 *)x;
		device const half4  *w4 = (device const half4 *)wh;
		float4 acc = float4(0.0f);
		for (uint i = lane; i < K4; i += 32u)
			acc = fma(x4[i], float4(w4[i]), acc);
		sum = (acc.x + acc.y) + (acc.z + acc.w);
	} else {
		for (uint i = lane; i < K; i += 32u)
			sum = fma(x[i], float(wh[i]), sum);
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_BF16>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	device const ushort *wb = (device const ushort *)wr;
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint K4 = K >> 2;
		device const float4  *x4 = (device const float4 *)x;
		device const ushort4 *w4 = (device const ushort4 *)wb;
		float4 acc = float4(0.0f);
		for (uint i = lane; i < K4; i += 32u) {
			const ushort4 u = w4[i];
			const float4 wf = float4(as_type<float>(uint(u.x) << 16),
						 as_type<float>(uint(u.y) << 16),
						 as_type<float>(uint(u.z) << 16),
						 as_type<float>(uint(u.w) << 16));
			acc = fma(x4[i], wf, acc);
		}
		sum = (acc.x + acc.y) + (acc.z + acc.w);
	} else {
		for (uint i = lane; i < K; i += 32u)
			sum = fma(x[i], as_type<float>(uint(wb[i]) << 16), sum);
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q4_0>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb     = K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 18ul;
		const float d = float(*(device const half *)blk);
		const ushort q16 = *(device const ushort *)(blk + 2u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bsum = xlo.x * float(int(q0 & 0x0Fu) - 8) +
				   xlo.y * float(int(q1 & 0x0Fu) - 8) +
				   xhi.x * float(int(q0 >> 4) - 8) +
				   xhi.y * float(int(q1 >> 4) - 8);
		sum = fma(d, bsum, sum);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 18ul;
			const float d = float(*(device const half *)blk);
			const uchar q = blk[2u + lane];
			device const float *xb = x + ulong(b) * 32ul;
			const float bsum = xb[lane] * float(int(q & 0x0Fu) - 8) +
					   xb[16u + lane] * float(int(q >> 4) - 8);
			sum = fma(d, bsum, sum);
		}
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_IQ4_NL>(device const float *x,
					     device const uchar *wr,
					     uint K,
					     uint lane)
{
	const uint nb     = K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 18ul;
		const float d = float(*(device const half *)blk);
		const ushort q16 = *(device const ushort *)(blk + 2u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bsum = xlo.x * float(int(kvalues_iq4nl[q0 & 0x0Fu])) +
				   xlo.y * float(int(kvalues_iq4nl[q1 & 0x0Fu])) +
				   xhi.x * float(int(kvalues_iq4nl[q0 >> 4])) +
				   xhi.y * float(int(kvalues_iq4nl[q1 >> 4]));
		sum = fma(d, bsum, sum);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 18ul;
			const float d = float(*(device const half *)blk);
			const uchar q = blk[2u + lane];
			device const float *xb = x + ulong(b) * 32ul;
			const float bsum = xb[lane] * float(int(kvalues_iq4nl[q & 0x0Fu])) +
					   xb[16u + lane] * float(int(kvalues_iq4nl[q >> 4]));
			sum = fma(d, bsum, sum);
		}
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q5_0>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb     = K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 22ul;
		const float d = float(*(device const half *)blk);
		device const ushort *qhp = (device const ushort *)(blk + 2u);
		const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
		const ushort q16 = *(device const ushort *)(blk + 6u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const uint xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bsum = xlo.x * (float((q0 & 0x0Fu) | xh0_0) - 16.0f) +
				   xlo.y * (float((q1 & 0x0Fu) | xh0_1) - 16.0f) +
				   xhi.x * (float((q0 >> 4) | xh1_0) - 16.0f) +
				   xhi.y * (float((q1 >> 4) | xh1_1) - 16.0f);
		sum = fma(d, bsum, sum);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 22ul;
			const float d = float(*(device const half *)blk);
			device const ushort *qhp = (device const ushort *)(blk + 2u);
			const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
			const uchar q = blk[6u + lane];
			const uint xh0 = ((qh >> lane) & 1u) << 4;
			const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			device const float *xb = x + ulong(b) * 32ul;
			const float bsum = xb[lane] * (float((q & 0x0Fu) | xh0) - 16.0f) +
					   xb[16u + lane] * (float((q >> 4) | xh1) - 16.0f);
			sum = fma(d, bsum, sum);
		}
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q5_1>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb     = K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 24ul;
		const half2 dm = *(device const half2 *)blk;
		const float d = float(dm.x);
		const float m = float(dm.y);
		const uint qh = *(device const uint *)(blk + 4u);
		const ushort q16 = *(device const ushort *)(blk + 8u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const uint xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bq = xlo.x * float((q0 & 0x0Fu) | xh0_0) +
				 xlo.y * float((q1 & 0x0Fu) | xh0_1) +
				 xhi.x * float((q0 >> 4) | xh1_0) +
				 xhi.y * float((q1 >> 4) | xh1_1);
		const float bx = (xlo.x + xlo.y) + (xhi.x + xhi.y);
		sum = fma(d, bq, fma(m, bx, sum));
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 24ul;
			const half2 dm = *(device const half2 *)blk;
			const float d = float(dm.x);
			const float m = float(dm.y);
			const uint qh = *(device const uint *)(blk + 4u);
			const uchar q = blk[8u + lane];
			const uint xh0 = ((qh >> lane) & 1u) << 4;
			const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			device const float *xb = x + ulong(b) * 32ul;
			const float x0 = xb[lane];
			const float x1 = xb[16u + lane];
			const float bq = x0 * float((q & 0x0Fu) | xh0) + x1 * float((q >> 4) | xh1);
			sum = fma(d, bq, fma(m, x0 + x1, sum));
		}
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q8_0>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb     = K >> 5;
	const uint lane_b = lane >> 3;
	const uint off    = (lane & 7u) * 4u;
	float sum = 0.0f;

	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 34ul;
		const float d = float(*(device const half *)blk);
		device const ushort *qp = (device const ushort *)(blk + 2u + off);
		const char4 qv = as_type<char4>(ushort2(qp[0], qp[1]));
		const float4 xv = *(device const float4 *)(x + ulong(b) * 32ul + off);
		sum = fma(d, dot(xv, float4(qv)), sum);
	}
	for (uint b = b0; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 34ul;
		const float d = float(*(device const half *)blk);
		const int q = int(as_type<char>(blk[2u + lane]));
		sum = fma(d, x[b * 32u + lane] * float(q), sum);
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q4_K>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb  = K >> 8;
	const uint j   = lane >> 3;
	const uint off = (lane & 7u) * 4u;
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 144ul;
		const half2 dm   = *(device const half2 *)blk;
		const float d    = float(dm.x);
		const float dmin = float(dm.y);
		uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * float(sc0);
		const float min1 = dmin * float(m0);
		const float d2   = d * float(sc1);
		const float min2 = dmin * float(m1);

		const uint q4 = *(device const uint *)(blk + 16u + j * 32u + off);
		const float4 lo = float4(float(q4 & 0x0Fu),
					 float((q4 >> 8) & 0x0Fu),
					 float((q4 >> 16) & 0x0Fu),
					 float((q4 >> 24) & 0x0Fu));
		const float4 hi = float4(float((q4 >> 4) & 0x0Fu),
					 float((q4 >> 12) & 0x0Fu),
					 float((q4 >> 20) & 0x0Fu),
					 float((q4 >> 28) & 0x0Fu));

		device const float *xb = x + ulong(b) * 256ul + j * 64u + off;
		const float4 xv0 = *(device const float4 *)xb;
		const float4 xv1 = *(device const float4 *)(xb + 32u);

		sum = fma(d1, dot(xv0, lo), fma(-min1, (xv0.x + xv0.y) + (xv0.z + xv0.w), sum));
		sum = fma(d2, dot(xv1, hi), fma(-min2, (xv1.x + xv1.y) + (xv1.z + xv1.w), sum));
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q5_K>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb  = K >> 8;
	const uint j   = lane >> 3;
	const uint off = (lane & 7u) * 4u;
	const uint u1  = 1u << (2u * j);
	const uint u2  = 2u << (2u * j);
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 176ul;
		const half2 dm   = *(device const half2 *)blk;
		const float d    = float(dm.x);
		const float dmin = float(dm.y);
		uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * float(sc0);
		const float min1 = dmin * float(m0);
		const float d2   = d * float(sc1);
		const float min2 = dmin * float(m1);

		const uint qh4 = *(device const uint *)(blk + 16u + off);
		const uint q4  = *(device const uint *)(blk + 48u + j * 32u + off);
		const float4 lo = float4(
			float((q4 & 0x0Fu)         + ((qh4 & u1)         ? 16u : 0u)),
			float(((q4 >> 8) & 0x0Fu)  + (((qh4 >> 8) & u1)  ? 16u : 0u)),
			float(((q4 >> 16) & 0x0Fu) + (((qh4 >> 16) & u1) ? 16u : 0u)),
			float(((q4 >> 24) & 0x0Fu) + (((qh4 >> 24) & u1) ? 16u : 0u)));
		const float4 hi = float4(
			float(((q4 >> 4) & 0x0Fu)  + ((qh4 & u2)         ? 16u : 0u)),
			float(((q4 >> 12) & 0x0Fu) + (((qh4 >> 8) & u2)  ? 16u : 0u)),
			float(((q4 >> 20) & 0x0Fu) + (((qh4 >> 16) & u2) ? 16u : 0u)),
			float(((q4 >> 28) & 0x0Fu) + (((qh4 >> 24) & u2) ? 16u : 0u)));

		device const float *xb = x + ulong(b) * 256ul + j * 64u + off;
		const float4 xv0 = *(device const float4 *)xb;
		const float4 xv1 = *(device const float4 *)(xb + 32u);

		sum = fma(d1, dot(xv0, lo), fma(-min1, (xv0.x + xv0.y) + (xv0.z + xv0.w), sum));
		sum = fma(d2, dot(xv1, hi), fma(-min2, (xv1.x + xv1.y) + (xv1.z + xv1.w), sum));
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q6_K>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb  = K >> 8;
	const uint n   = lane >> 4;
	const uint off = (lane & 15u) * 2u;
	const uint is  = (lane & 15u) >> 3;
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 210ul;
		device const uchar *qlp = blk + n * 64u;
		device const uchar *qhp = blk + 128u + n * 32u;
		device const char  *scp = (device const char *)(blk + 192u + n * 8u);
		const float d = float(*(device const half *)(blk + 208u));

		const ushort ql0_2 = *(device const ushort *)(qlp + off);
		const ushort ql1_2 = *(device const ushort *)(qlp + 32u + off);
		const ushort qh_2  = *(device const ushort *)(qhp + off);

		const uchar ql0a = uchar(ql0_2 & 0xFFu), ql0b = uchar(ql0_2 >> 8);
		const uchar ql1a = uchar(ql1_2 & 0xFFu), ql1b = uchar(ql1_2 >> 8);
		const uchar qha  = uchar(qh_2  & 0xFFu), qhb  = uchar(qh_2  >> 8);

		const float2 q1 = float2(float(int((ql0a & 0x0Fu) | (((qha >> 0) & 3u) << 4)) - 32),
					 float(int((ql0b & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32));
		const float2 q2 = float2(float(int((ql1a & 0x0Fu) | (((qha >> 2) & 3u) << 4)) - 32),
					 float(int((ql1b & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32));
		const float2 q3 = float2(float(int((ql0a >> 4)    | (((qha >> 4) & 3u) << 4)) - 32),
					 float(int((ql0b >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32));
		const float2 q4 = float2(float(int((ql1a >> 4)    | (((qha >> 6) & 3u) << 4)) - 32),
					 float(int((ql1b >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32));

		device const float *xn = x + ulong(b) * 256ul + n * 128u + off;
		const float2 x0 = *(device const float2 *)(xn +  0u);
		const float2 x1 = *(device const float2 *)(xn + 32u);
		const float2 x2 = *(device const float2 *)(xn + 64u);
		const float2 x3 = *(device const float2 *)(xn + 96u);

		const float bsum = float(scp[is + 0u]) * dot(x0, q1) +
				   float(scp[is + 2u]) * dot(x1, q2) +
				   float(scp[is + 4u]) * dot(x2, q3) +
				   float(scp[is + 6u]) * dot(x3, q4);
		sum = fma(d, bsum, sum);
	}
	return simd_sum(sum);
}

/* NVFP4: 4 blocks per pass, 8 lanes per block; lane w owns the 4 nibble bytes of word w (8 elements). */
template <>
inline float dot_quant_row_simd<GGML_NVFP4>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	const uint nb     = K >> 6;
	const uint lane_b = lane >> 3;
	const uint w      = lane & 7u;
	const uint s      = w >> 1;
	const uint e0     = s * 16u + (w & 1u) * 4u;
	float sum = 0.0f;

	for (uint b0 = 0u; b0 < nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		if (b < nb) {
			device const uchar *blk = wr + ulong(b) * 36ul;
			const float d = ue4m3_to_f32(uint(blk[s]));
			const uint q = *(device const uint *)(blk + 4u + w * 4u);
			const float4 lo = float4(float(kvalues_nvfp4[q & 0xFu]),
						 float(kvalues_nvfp4[(q >> 8) & 0xFu]),
						 float(kvalues_nvfp4[(q >> 16) & 0xFu]),
						 float(kvalues_nvfp4[(q >> 24) & 0xFu]));
			const float4 hi = float4(float(kvalues_nvfp4[(q >> 4) & 0xFu]),
						 float(kvalues_nvfp4[(q >> 12) & 0xFu]),
						 float(kvalues_nvfp4[(q >> 20) & 0xFu]),
						 float(kvalues_nvfp4[(q >> 28) & 0xFu]));
			device const float *xb = x + ulong(b) * 64ul + e0;
			const float4 x0 = *(device const float4 *)xb;
			const float4 x1 = *(device const float4 *)(xb + 8u);
			sum = fma(d, dot(x0, lo) + dot(x1, hi), sum);
		}
	}
	return simd_sum(sum);
}

inline float dot_quant_row_any(uint qtype,
			       device const float *x,
			       device const uchar *wr,
			       uint K,
			       uint lane)
{
	switch (qtype) {
	case GGML_F32:         return dot_quant_row_simd<GGML_F32>(x, wr, K, lane);
	case GGML_F16:         return dot_quant_row_simd<GGML_F16>(x, wr, K, lane);
	case GGML_BF16:        return dot_quant_row_simd<GGML_BF16>(x, wr, K, lane);
	case GGML_Q4_0:        return dot_quant_row_simd<GGML_Q4_0>(x, wr, K, lane);
	case GGML_Q5_0:        return dot_quant_row_simd<GGML_Q5_0>(x, wr, K, lane);
	case GGML_Q5_1:        return dot_quant_row_simd<GGML_Q5_1>(x, wr, K, lane);
	case GGML_Q8_0:        return dot_quant_row_simd<GGML_Q8_0>(x, wr, K, lane);
	case GGML_Q4_K:        return dot_quant_row_simd<GGML_Q4_K>(x, wr, K, lane);
	case GGML_Q5_K:        return dot_quant_row_simd<GGML_Q5_K>(x, wr, K, lane);
	case GGML_Q6_K:        return dot_quant_row_simd<GGML_Q6_K>(x, wr, K, lane);
	case GGML_IQ4_NL:      return dot_quant_row_simd<GGML_IQ4_NL>(x, wr, K, lane);
	case GGML_NVFP4:       return dot_quant_row_simd<GGML_NVFP4>(x, wr, K, lane);
	default:               return 0.0f;
	}
}


/* -------------------------------------------------------------------------- */
/* 1. embed_lookup: dequantize token_embd rows into FP32 [n_tokens, d_model]  */
/*    Grid: (n_tokens, 1, 1) threadgroups, 256 threads per threadgroup        */
/* -------------------------------------------------------------------------- */

kernel void embed_lookup(device const uchar  *emb_w     [[buffer(0)]],
			 device const int    *token_ids [[buffer(1)]],
			 device float        *out       [[buffer(2)]],
			 constant EmbedParams &p        [[buffer(3)]],
			 uint tgid                      [[threadgroup_position_in_grid]],
			 uint tid                       [[thread_index_in_threadgroup]],
			 uint tg_size                   [[threads_per_threadgroup]],
			 uint sg                        [[simdgroup_index_in_threadgroup]],
			 uint lane                      [[thread_index_in_simdgroup]],
			 uint n_sg                      [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_tokens)
		return;

	const uint tok = uint(token_ids[tgid]);
	device const uchar *row = emb_w + ulong(tok) * ulong(p.row_bytes);
	device float *dst = out + ulong(tgid) * ulong(p.d_model);
	const uint d = p.d_model;

	switch (p.ggml_type) {
	case GGML_F32: {
		device const float *src = (device const float *)row;
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = src[i];
		return;
	}
	case GGML_F16: {
		device const half *src = (device const half *)row;
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = float(src[i]);
		return;
	}
	case GGML_BF16: {
		device const ushort *src = (device const ushort *)row;
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = as_type<float>(uint(src[i]) << 16);
		return;
	}
	case GGML_Q4_0: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 18ul;
				const float sc = float(*(device const half *)blk);
				const uchar q = blk[2u + lane];
				dst[b * 32u + lane]       = sc * float(int(q & 0x0Fu) - 8);
				dst[b * 32u + 16u + lane] = sc * float(int(q >> 4) - 8);
			}
		}
		return;
	}
	case GGML_IQ4_NL: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 18ul;
				const float sc = float(*(device const half *)blk);
				const uchar q = blk[2u + lane];
				dst[b * 32u + lane]       = sc * float(int(kvalues_iq4nl[q & 0x0Fu]));
				dst[b * 32u + 16u + lane] = sc * float(int(kvalues_iq4nl[q >> 4]));
			}
		}
		return;
	}
	case GGML_Q5_0: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 22ul;
				const float sc = float(*(device const half *)blk);
				device const ushort *qhp = (device const ushort *)(blk + 2u);
				const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
				const uchar q = blk[6u + lane];
				const uint xh0 = ((qh >> lane) & 1u) << 4;
				const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
				dst[b * 32u + lane]       = sc * (float((q & 0x0Fu) | xh0) - 16.0f);
				dst[b * 32u + 16u + lane] = sc * (float((q >> 4) | xh1) - 16.0f);
			}
		}
		return;
	}
	case GGML_Q5_1: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 24ul;
				const half2 dm = *(device const half2 *)blk;
				const float sc = float(dm.x);
				const float mv = float(dm.y);
				const uint qh = *(device const uint *)(blk + 4u);
				const uchar q = blk[8u + lane];
				const uint xh0 = ((qh >> lane) & 1u) << 4;
				const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
				dst[b * 32u + lane]       = sc * float((q & 0x0Fu) | xh0) + mv;
				dst[b * 32u + 16u + lane] = sc * float((q >> 4) | xh1) + mv;
			}
		}
		return;
	}
	case GGML_Q8_0: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			device const uchar *blk = row + ulong(b) * 34ul;
			const float sc = float(*(device const half *)blk);
			const int q = int(as_type<char>(blk[2u + lane]));
			dst[b * 32u + lane] = sc * float(q);
		}
		return;
	}
	case GGML_Q4_K: {
		const uint nb = d >> 8;
		const uint total_groups = nb * 4u;
		for (uint gj = sg; gj < total_groups; gj += n_sg) {
			const uint b = gj >> 2;
			const uint j = gj & 3u;
			device const uchar *blk = row + ulong(b) * 144ul;
			const half2 dm = *(device const half2 *)blk;
			const float sc = float(dm.x);
			const float mv = float(dm.y);
			device const uchar *scales = blk + 4u;
			device const uchar *qs = blk + 16u;

			uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * float(sc0);
			const float min1 = mv * float(m0);
			const float d2   = sc * float(sc1);
			const float min2 = mv * float(m1);

			const uchar q = qs[j * 32u + lane];
			const uint base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * float(q & 0x0Fu) - min1;
			dst[base + 32u + lane] = d2 * float(q >> 4)    - min2;
		}
		return;
	}
	case GGML_Q5_K: {
		const uint nb = d >> 8;
		const uint total_groups = nb * 4u;
		for (uint gj = sg; gj < total_groups; gj += n_sg) {
			const uint b = gj >> 2;
			const uint j = gj & 3u;
			device const uchar *blk = row + ulong(b) * 176ul;
			const half2 dm = *(device const half2 *)blk;
			const float sc = float(dm.x);
			const float mv = float(dm.y);
			device const uchar *scales = blk + 4u;
			device const uchar *qh     = blk + 16u;
			device const uchar *qs     = blk + 48u;

			uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * float(sc0);
			const float min1 = mv * float(m0);
			const float d2   = sc * float(sc1);
			const float min2 = mv * float(m1);

			const uchar q   = qs[j * 32u + lane];
			const uchar qhb = qh[lane];
			const uchar u1  = uchar(1u << (2u * j));
			const uchar u2  = uchar(2u << (2u * j));
			const uint q1   = uint(q & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint q2   = uint(q >> 4)    + ((qhb & u2) ? 16u : 0u);
			const uint base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * float(q1) - min1;
			dst[base + 32u + lane] = d2 * float(q2) - min2;
		}
		return;
	}
	case GGML_Q6_K: {
		const uint nb = d >> 8;
		const uint total_halves = nb * 2u;
		const uint is = lane >> 4;
		for (uint hn = sg; hn < total_halves; hn += n_sg) {
			const uint b = hn >> 1;
			const uint n = hn & 1u;
			device const uchar *blk = row + ulong(b) * 210ul;
			device const uchar *qlp = blk + n * 64u;
			device const uchar *qhp = blk + 128u + n * 32u;
			device const char  *scp = (device const char *)(blk + 192u + n * 8u);
			const float sc = float(*(device const half *)(blk + 208u));

			const uchar ql0 = qlp[lane];
			const uchar ql1 = qlp[lane + 32u];
			const uchar qhv = qhp[lane];

			const int q1 = int((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int q2 = int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int q3 = int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int q4 = int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const uint base = b * 256u + n * 128u;
			dst[base + lane +  0u] = sc * float(scp[is + 0u]) * float(q1);
			dst[base + lane + 32u] = sc * float(scp[is + 2u]) * float(q2);
			dst[base + lane + 64u] = sc * float(scp[is + 4u]) * float(q3);
			dst[base + lane + 96u] = sc * float(scp[is + 6u]) * float(q4);
		}
		return;
	}
	case GGML_NVFP4: {
		const uint nb = d >> 6;
		for (uint b = sg; b < nb; b += n_sg) {
			device const uchar *blk = row + ulong(b) * 36ul;
			for (uint e = lane; e < 64u; e += 32u) {
				const uint s = e >> 4;
				const uint r = e & 15u;
				const uint q = uint(blk[4u + s * 8u + (r & 7u)]);
				const uint nib = (r < 8u) ? (q & 0xFu) : (q >> 4);
				dst[b * 64u + e] = float(kvalues_nvfp4[nib]) * ue4m3_to_f32(uint(blk[s]));
			}
		}
		return;
	}
	default:
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. Specialized vectorized GGML quantized matrix multiplication kernels     */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1) TGs, 128 threads (4 simdgrps)*/
/*    - Single-token decode (nt == 1): vectorized float4/half2/uint path      */
/*    - Batched (nt > 1): scalar-register MATMUL_TILE_T = 4 (zero spill!)     */
/* -------------------------------------------------------------------------- */

kernel void matmul_f32(device const float   *X    [[buffer(0)]],
		       device const uchar   *W    [[buffer(1)]],
		       device const float   *bias [[buffer(2)]],
		       device float         *Y    [[buffer(3)]],
		       constant MatmulParams &p   [[buffer(4)]],
		       uint2 tgid                 [[threadgroup_position_in_grid]],
		       uint  sg                   [[simdgroup_index_in_threadgroup]],
		       uint  lane                 [[thread_index_in_simdgroup]],
		       uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_F32>(x0, wru, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const float *wr = (device const float *)wru;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint i = lane; i < p.K; i += 32u) {
		const float wv = wr[i];
		s0 = fma(x0[i], wv, s0);
		s1 = fma(x1[i], wv, s1);
		s2 = fma(x2[i], wv, s2);
		s3 = fma(x3[i], wv, s3);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_f16(device const float   *X    [[buffer(0)]],
		       device const uchar   *W    [[buffer(1)]],
		       device const float   *bias [[buffer(2)]],
		       device float         *Y    [[buffer(3)]],
		       constant MatmulParams &p   [[buffer(4)]],
		       uint2 tgid                 [[threadgroup_position_in_grid]],
		       uint  sg                   [[simdgroup_index_in_threadgroup]],
		       uint  lane                 [[thread_index_in_simdgroup]],
		       uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_F16>(x0, wru, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const half  *wr = (device const half *)wru;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint i = lane; i < p.K; i += 32u) {
		const float wv = float(wr[i]);
		s0 = fma(x0[i], wv, s0);
		s1 = fma(x1[i], wv, s1);
		s2 = fma(x2[i], wv, s2);
		s3 = fma(x3[i], wv, s3);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_bf16(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_BF16>(x0, wru, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float  *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float  *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float  *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const ushort *wr = (device const ushort *)wru;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint i = lane; i < p.K; i += 32u) {
		const float wv = as_type<float>(uint(wr[i]) << 16);
		s0 = fma(x0[i], wv, s0);
		s1 = fma(x1[i], wv, s1);
		s2 = fma(x2[i], wv, s2);
		s3 = fma(x3[i], wv, s3);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q4_0(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q4_0>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb = p.K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2 = (lane & 7u) * 2u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 18ul;
		const float d = float(*(device const half *)blk);
		const ushort q16 = *(device const ushort *)(blk + 2u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const float2 wlo = float2(d * float(int(q0 & 0x0Fu) - 8), d * float(int(q1 & 0x0Fu) - 8));
		const float2 whi = float2(d * float(int(q0 >> 4) - 8),    d * float(int(q1 >> 4) - 8));
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 18ul;
			const float d = float(*(device const half *)blk);
			const uchar q = blk[2u + lane];
			const float w0 = d * float(int(q & 0x0Fu) - 8);
			const float w1 = d * float(int(q >> 4) - 8);
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_iq4_nl(device const float   *X    [[buffer(0)]],
			  device const uchar   *W    [[buffer(1)]],
			  device const float   *bias [[buffer(2)]],
			  device float         *Y    [[buffer(3)]],
			  constant MatmulParams &p   [[buffer(4)]],
			  uint2 tgid                 [[threadgroup_position_in_grid]],
			  uint  sg                   [[simdgroup_index_in_threadgroup]],
			  uint  lane                 [[thread_index_in_simdgroup]],
			  uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_IQ4_NL>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb = p.K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2 = (lane & 7u) * 2u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 18ul;
		const float d = float(*(device const half *)blk);
		const ushort q16 = *(device const ushort *)(blk + 2u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const float2 wlo = float2(d * float(int(kvalues_iq4nl[q0 & 0x0Fu])),
					  d * float(int(kvalues_iq4nl[q1 & 0x0Fu])));
		const float2 whi = float2(d * float(int(kvalues_iq4nl[q0 >> 4])),
					  d * float(int(kvalues_iq4nl[q1 >> 4])));
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 18ul;
			const float d = float(*(device const half *)blk);
			const uchar q = blk[2u + lane];
			const float w0 = d * float(int(kvalues_iq4nl[q & 0x0Fu]));
			const float w1 = d * float(int(kvalues_iq4nl[q >> 4]));
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q5_0(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q5_0>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb = p.K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2 = (lane & 7u) * 2u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 22ul;
		const float d = float(*(device const half *)blk);
		device const ushort *qhp = (device const ushort *)(blk + 2u);
		const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
		const ushort q16 = *(device const ushort *)(blk + 6u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const uint xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float2 wlo = float2(d * (float((q0 & 0x0Fu) | xh0_0) - 16.0f),
					  d * (float((q1 & 0x0Fu) | xh0_1) - 16.0f));
		const float2 whi = float2(d * (float((q0 >> 4) | xh1_0) - 16.0f),
					  d * (float((q1 >> 4) | xh1_1) - 16.0f));
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 22ul;
			const float d = float(*(device const half *)blk);
			device const ushort *qhp = (device const ushort *)(blk + 2u);
			const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
			const uchar q = blk[6u + lane];
			const uint xh0 = ((qh >> lane) & 1u) << 4;
			const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * (float((q & 0x0Fu) | xh0) - 16.0f);
			const float w1 = d * (float((q >> 4) | xh1) - 16.0f);
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q5_1(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q5_1>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb = p.K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2 = (lane & 7u) * 2u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 24ul;
		const half2 dm = *(device const half2 *)blk;
		const float d = float(dm.x);
		const float m = float(dm.y);
		const uint qh = *(device const uint *)(blk + 4u);
		const ushort q16 = *(device const ushort *)(blk + 8u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const uint xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float2 wlo = float2(d * float((q0 & 0x0Fu) | xh0_0) + m,
					  d * float((q1 & 0x0Fu) | xh0_1) + m);
		const float2 whi = float2(d * float((q0 >> 4) | xh1_0) + m,
					  d * float((q1 >> 4) | xh1_1) + m);
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 24ul;
			const half2 dm = *(device const half2 *)blk;
			const float d = float(dm.x);
			const float m = float(dm.y);
			const uint qh = *(device const uint *)(blk + 4u);
			const uchar q = blk[8u + lane];
			const uint xh0 = ((qh >> lane) & 1u) << 4;
			const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * float((q & 0x0Fu) | xh0) + m;
			const float w1 = d * float((q >> 4) | xh1) + m;
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q8_0(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q8_0>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb     = p.K >> 5;
	const uint lane_b = lane >> 3;
	const uint off    = (lane & 7u) * 4u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 34ul;
		const float d = float(*(device const half *)blk);
		device const ushort *qp = (device const ushort *)(blk + 2u + off);
		const float4 wv = d * float4(as_type<char4>(ushort2(qp[0], qp[1])));
		const ulong idx = ulong(b) * 32ul + off;
		s0 += dot(*(device const float4 *)(x0 + idx), wv);
		s1 += dot(*(device const float4 *)(x1 + idx), wv);
		s2 += dot(*(device const float4 *)(x2 + idx), wv);
		s3 += dot(*(device const float4 *)(x3 + idx), wv);
	}
	for (uint b = b0; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 34ul;
		const float wv = float(*(device const half *)blk) * float(int(as_type<char>(blk[2u + lane])));
		const uint idx = b * 32u + lane;
		s0 = fma(x0[idx], wv, s0);
		s1 = fma(x1[idx], wv, s1);
		s2 = fma(x2[idx], wv, s2);
		s3 = fma(x3[idx], wv, s3);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q4_k(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q4_K>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb  = p.K >> 8;
	const uint j   = lane >> 3;
	const uint off = (lane & 7u) * 4u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 144ul;
		const half2 dm   = *(device const half2 *)blk;
		const float d    = float(dm.x);
		const float dmin = float(dm.y);
		uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * float(sc0);
		const float min1 = dmin * float(m0);
		const float d2   = d * float(sc1);
		const float min2 = dmin * float(m1);

		const uint q4 = *(device const uint *)(blk + 16u + j * 32u + off);
		const float4 w0 = fma(float4(float(q4 & 0x0Fu),
					     float((q4 >> 8) & 0x0Fu),
					     float((q4 >> 16) & 0x0Fu),
					     float((q4 >> 24) & 0x0Fu)), d1, -min1);
		const float4 w1 = fma(float4(float((q4 >> 4) & 0x0Fu),
					     float((q4 >> 12) & 0x0Fu),
					     float((q4 >> 20) & 0x0Fu),
					     float((q4 >> 28) & 0x0Fu)), d2, -min2);

		const ulong idx0 = ulong(b) * 256ul + j * 64u + off;
		const ulong idx1 = idx0 + 32ul;
		s0 += dot(*(device const float4 *)(x0 + idx0), w0) + dot(*(device const float4 *)(x0 + idx1), w1);
		s1 += dot(*(device const float4 *)(x1 + idx0), w0) + dot(*(device const float4 *)(x1 + idx1), w1);
		s2 += dot(*(device const float4 *)(x2 + idx0), w0) + dot(*(device const float4 *)(x2 + idx1), w1);
		s3 += dot(*(device const float4 *)(x3 + idx0), w0) + dot(*(device const float4 *)(x3 + idx1), w1);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q5_k(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q5_K>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb  = p.K >> 8;
	const uint j   = lane >> 3;
	const uint off = (lane & 7u) * 4u;
	const uint u1  = 1u << (2u * j);
	const uint u2  = 2u << (2u * j);

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 176ul;
		const half2 dm   = *(device const half2 *)blk;
		const float d    = float(dm.x);
		const float dmin = float(dm.y);
		uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * float(sc0);
		const float min1 = dmin * float(m0);
		const float d2   = d * float(sc1);
		const float min2 = dmin * float(m1);

		const uint qh4 = *(device const uint *)(blk + 16u + off);
		const uint q4  = *(device const uint *)(blk + 48u + j * 32u + off);
		const float4 w0 = fma(float4(
			float((q4 & 0x0Fu)         + ((qh4 & u1)         ? 16u : 0u)),
			float(((q4 >> 8) & 0x0Fu)  + (((qh4 >> 8) & u1)  ? 16u : 0u)),
			float(((q4 >> 16) & 0x0Fu) + (((qh4 >> 16) & u1) ? 16u : 0u)),
			float(((q4 >> 24) & 0x0Fu) + (((qh4 >> 24) & u1) ? 16u : 0u))), d1, -min1);
		const float4 w1 = fma(float4(
			float(((q4 >> 4) & 0x0Fu)  + ((qh4 & u2)         ? 16u : 0u)),
			float(((q4 >> 12) & 0x0Fu) + (((qh4 >> 8) & u2)  ? 16u : 0u)),
			float(((q4 >> 20) & 0x0Fu) + (((qh4 >> 16) & u2) ? 16u : 0u)),
			float(((q4 >> 28) & 0x0Fu) + (((qh4 >> 24) & u2) ? 16u : 0u))), d2, -min2);

		const ulong idx0 = ulong(b) * 256ul + j * 64u + off;
		const ulong idx1 = idx0 + 32ul;
		s0 += dot(*(device const float4 *)(x0 + idx0), w0) + dot(*(device const float4 *)(x0 + idx1), w1);
		s1 += dot(*(device const float4 *)(x1 + idx0), w0) + dot(*(device const float4 *)(x1 + idx1), w1);
		s2 += dot(*(device const float4 *)(x2 + idx0), w0) + dot(*(device const float4 *)(x2 + idx1), w1);
		s3 += dot(*(device const float4 *)(x3 + idx0), w0) + dot(*(device const float4 *)(x3 + idx1), w1);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q6_k(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q6_K>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb  = p.K >> 8;
	const uint n   = lane >> 4;
	const uint off = (lane & 15u) * 2u;
	const uint is  = (lane & 15u) >> 3;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 210ul;
		device const uchar *qlp = blk + n * 64u;
		device const uchar *qhp = blk + 128u + n * 32u;
		device const char  *scp = (device const char *)(blk + 192u + n * 8u);
		const float d = float(*(device const half *)(blk + 208u));

		const ushort ql0_2 = *(device const ushort *)(qlp + off);
		const ushort ql1_2 = *(device const ushort *)(qlp + 32u + off);
		const ushort qh_2  = *(device const ushort *)(qhp + off);

		const uchar ql0a = uchar(ql0_2 & 0xFFu), ql0b = uchar(ql0_2 >> 8);
		const uchar ql1a = uchar(ql1_2 & 0xFFu), ql1b = uchar(ql1_2 >> 8);
		const uchar qha  = uchar(qh_2  & 0xFFu), qhb  = uchar(qh_2  >> 8);

		const float2 w0 = (d * float(scp[is + 0u])) * float2(
			float(int((ql0a & 0x0Fu) | (((qha >> 0) & 3u) << 4)) - 32),
			float(int((ql0b & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32));
		const float2 w1 = (d * float(scp[is + 2u])) * float2(
			float(int((ql1a & 0x0Fu) | (((qha >> 2) & 3u) << 4)) - 32),
			float(int((ql1b & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32));
		const float2 w2 = (d * float(scp[is + 4u])) * float2(
			float(int((ql0a >> 4)    | (((qha >> 4) & 3u) << 4)) - 32),
			float(int((ql0b >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32));
		const float2 w3 = (d * float(scp[is + 6u])) * float2(
			float(int((ql1a >> 4)    | (((qha >> 6) & 3u) << 4)) - 32),
			float(int((ql1b >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32));

		const ulong base = ulong(b) * 256ul + n * 128ul + off;
		s0 += dot(*(device const float2 *)(x0 + base +  0ul), w0) +
		      dot(*(device const float2 *)(x0 + base + 32ul), w1) +
		      dot(*(device const float2 *)(x0 + base + 64ul), w2) +
		      dot(*(device const float2 *)(x0 + base + 96ul), w3);
		s1 += dot(*(device const float2 *)(x1 + base +  0ul), w0) +
		      dot(*(device const float2 *)(x1 + base + 32ul), w1) +
		      dot(*(device const float2 *)(x1 + base + 64ul), w2) +
		      dot(*(device const float2 *)(x1 + base + 96ul), w3);
		s2 += dot(*(device const float2 *)(x2 + base +  0ul), w0) +
		      dot(*(device const float2 *)(x2 + base + 32ul), w1) +
		      dot(*(device const float2 *)(x2 + base + 64ul), w2) +
		      dot(*(device const float2 *)(x2 + base + 96ul), w3);
		s3 += dot(*(device const float2 *)(x3 + base +  0ul), w0) +
		      dot(*(device const float2 *)(x3 + base + 32ul), w1) +
		      dot(*(device const float2 *)(x3 + base + 64ul), w2) +
		      dot(*(device const float2 *)(x3 + base + 96ul), w3);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_nvfp4(device const float   *X    [[buffer(0)]],
			 device const uchar   *W    [[buffer(1)]],
			 device const float   *bias [[buffer(2)]],
			 device float         *Y    [[buffer(3)]],
			 constant MatmulParams &p   [[buffer(4)]],
			 uint2 tgid                 [[threadgroup_position_in_grid]],
			 uint  sg                   [[simdgroup_index_in_threadgroup]],
			 uint  lane                 [[thread_index_in_simdgroup]],
			 uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_NVFP4>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb     = p.K >> 6;
	const uint lane_b = lane >> 3;
	const uint w      = lane & 7u;
	const uint s      = w >> 1;
	const uint e0     = s * 16u + (w & 1u) * 4u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b0 = 0u; b0 < nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		if (b < nb) {
			device const uchar *blk = wr + ulong(b) * 36ul;
			const float d = ue4m3_to_f32(uint(blk[s]));
			const uint q = *(device const uint *)(blk + 4u + w * 4u);
			const float4 wlo = d * float4(float(kvalues_nvfp4[q & 0xFu]),
						      float(kvalues_nvfp4[(q >> 8) & 0xFu]),
						      float(kvalues_nvfp4[(q >> 16) & 0xFu]),
						      float(kvalues_nvfp4[(q >> 24) & 0xFu]));
			const float4 whi = d * float4(float(kvalues_nvfp4[(q >> 4) & 0xFu]),
						      float(kvalues_nvfp4[(q >> 12) & 0xFu]),
						      float(kvalues_nvfp4[(q >> 20) & 0xFu]),
						      float(kvalues_nvfp4[(q >> 28) & 0xFu]));
			const ulong idx = ulong(b) * 64ul + e0;
			s0 += dot(*(device const float4 *)(x0 + idx), wlo) + dot(*(device const float4 *)(x0 + idx + 8ul), whi);
			s1 += dot(*(device const float4 *)(x1 + idx), wlo) + dot(*(device const float4 *)(x1 + idx + 8ul), whi);
			s2 += dot(*(device const float4 *)(x2 + idx), wlo) + dot(*(device const float4 *)(x2 + idx + 8ul), whi);
			s3 += dot(*(device const float4 *)(x3 + idx), wlo) + dot(*(device const float4 *)(x3 + idx + 8ul), whi);
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

/*
 * moe_gate_up_swiglu_<quant>:
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), 128 threads (4 simdgroups)
 *   Filters exp_start <= eid < exp_end; supports both separate & fused gate_up_exps.
 */
template <uint QTYPE>
inline void moe_gate_up_swiglu_impl(device const float       *X          ,
				    device const uchar       *gate_w     ,
				    device const uchar       *up_w       ,
				    device const int         *expert_ids ,
				    device float             *moe_act    ,
				    constant MoeGateUpParams &p          ,
				    uint2 tgid                           ,
				    uint  sg                             ,
				    uint  lane                           ,
				    uint  n_sg                           )
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.d_ff_exp || tk >= p.n_tokens * p.top_k)
		return;

	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	device const float *xt   = X + ulong(t) * ulong(p.d_model);
	device const uchar *grow = gate_w + ulong(le) * p.gate_exp_stride + ulong(r) * ulong(p.gate_row_bytes);
	device const uchar *urow = up_w + p.up_base_offset + ulong(le) * p.up_exp_stride + ulong(r) * ulong(p.up_row_bytes);

	const float g = dot_quant_row_simd<QTYPE>(xt, grow, p.d_model, lane);
	const float u = dot_quant_row_simd<QTYPE>(xt, urow, p.d_model, lane);
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_KERNEL(NAME, QTYPE)                                     \
kernel void NAME(device const float       *X          [[buffer(0)]],               \
		 device const uchar       *gate_w     [[buffer(1)]],               \
		 device const uchar       *up_w       [[buffer(2)]],               \
		 device const int         *expert_ids [[buffer(3)]],               \
		 device float             *moe_act    [[buffer(4)]],               \
		 constant MoeGateUpParams &p          [[buffer(5)]],               \
		 uint2 tgid                           [[threadgroup_position_in_grid]], \
		 uint  sg                             [[simdgroup_index_in_threadgroup]], \
		 uint  lane                           [[thread_index_in_simdgroup]], \
		 uint  n_sg                           [[simdgroups_per_threadgroup]]) \
{                                                                                  \
	moe_gate_up_swiglu_impl<QTYPE>(X, gate_w, up_w, expert_ids, moe_act, p,    \
				       tgid, sg, lane, n_sg);                      \
}

DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_f32,    GGML_F32)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_f16,    GGML_F16)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_bf16,   GGML_BF16)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q4_0,   GGML_Q4_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_0,   GGML_Q5_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_1,   GGML_Q5_1)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q8_0,   GGML_Q8_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q4_k,   GGML_Q4_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_k,   GGML_Q5_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q6_k,   GGML_Q6_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq4_nl,     GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_nvfp4,     GGML_NVFP4)

/* Fallback when gate_exps and up_exps have different quant types */
kernel void moe_gate_up_swiglu_generic(device const float       *X          [[buffer(0)]],
				       device const uchar       *gate_w     [[buffer(1)]],
				       device const uchar       *up_w       [[buffer(2)]],
				       device const int         *expert_ids [[buffer(3)]],
				       device float             *moe_act    [[buffer(4)]],
				       constant MoeGateUpParams &p          [[buffer(5)]],
				       uint2 tgid                           [[threadgroup_position_in_grid]],
				       uint  sg                             [[simdgroup_index_in_threadgroup]],
				       uint  lane                           [[thread_index_in_simdgroup]],
				       uint  n_sg                           [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.d_ff_exp || tk >= p.n_tokens * p.top_k)
		return;
	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;
	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	device const float *xt   = X + ulong(t) * ulong(p.d_model);
	device const uchar *grow = gate_w + ulong(le) * p.gate_exp_stride + ulong(r) * ulong(p.gate_row_bytes);
	device const uchar *urow = up_w + p.up_base_offset + ulong(le) * p.up_exp_stride + ulong(r) * ulong(p.up_row_bytes);

	const float g = dot_quant_row_any(p.gate_type, xt, grow, p.d_model, lane);
	const float u = dot_quant_row_any(p.up_type,   xt, urow, p.d_model, lane);
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = silu_f32(g) * u;
}

/*
 * moe_gate_up_situ_<quant>:
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), 128 threads (4 simdgroups)
 *   Fused [2 * d_ff_exp, d_model] gate/up experts (gate rows first) with the per-expert
 *   output scale gu_scale[expert]: g = scale * gate . x, u = scale * up . x and
 *     act = beta * tanh(g / beta) * sigmoid(g) * (linear_beta * tanh(u / linear_beta)).
 *   Filters exp_start <= eid < exp_end like moe_gate_up_swiglu_<quant>.
 */
template <uint QTYPE>
inline void moe_gate_up_situ_impl(device const float          *X          ,
				  device const uchar          *gate_up_w  ,
				  device const float          *gu_scale   ,
				  device const int            *expert_ids ,
				  device float                *moe_act    ,
				  constant MoeGateUpSituParams &p         ,
				  uint2 tgid                              ,
				  uint  sg                                ,
				  uint  lane                              ,
				  uint  n_sg                              )
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.d_ff_exp || tk >= p.n_tokens * p.top_k)
		return;

	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	device const float *xt   = X + ulong(t) * ulong(p.d_model);
	device const uchar *grow = gate_up_w + ulong(le) * p.exp_stride + ulong(r) * ulong(p.row_bytes);
	device const uchar *urow = grow + p.up_base_offset;

	const float es = gu_scale[eid];
	const float g  = dot_quant_row_simd<QTYPE>(xt, grow, p.d_model, lane) * es;
	const float u  = dot_quant_row_simd<QTYPE>(xt, urow, p.d_model, lane) * es;
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = situ_f32(g, u, p.beta, p.linear_beta);
}

#define DEFINE_MOE_GATE_UP_SITU_KERNEL(NAME, QTYPE)                                     \
kernel void NAME(device const float           *X          [[buffer(0)]],               \
		 device const uchar           *gate_up_w  [[buffer(1)]],               \
		 device const float           *gu_scale   [[buffer(2)]],               \
		 device const int             *expert_ids [[buffer(3)]],               \
		 device float                 *moe_act    [[buffer(4)]],               \
		 constant MoeGateUpSituParams &p          [[buffer(5)]],               \
		 uint2 tgid                               [[threadgroup_position_in_grid]], \
		 uint  sg                                 [[simdgroup_index_in_threadgroup]], \
		 uint  lane                               [[thread_index_in_simdgroup]], \
		 uint  n_sg                               [[simdgroups_per_threadgroup]]) \
{                                                                                       \
	moe_gate_up_situ_impl<QTYPE>(X, gate_up_w, gu_scale, expert_ids, moe_act, p,    \
				     tgid, sg, lane, n_sg);                             \
}

DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_f32,    GGML_F32)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_f16,    GGML_F16)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_bf16,   GGML_BF16)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q4_0,   GGML_Q4_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q5_0,   GGML_Q5_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q5_1,   GGML_Q5_1)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q8_0,   GGML_Q8_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q4_k,   GGML_Q4_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q5_k,   GGML_Q5_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q6_k,   GGML_Q6_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq4_nl, GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_nvfp4,  GGML_NVFP4)

/*
 * moe_down_weighted_reduce_<quant>:
 *   Grid: (ceil(d_model / 4), n_tokens, 1), 128 threads (4 simdgroups)
 *   Single-pass weighted reduction over active local experts [exp_start, exp_end).
 *   Zeroes output cleanly when a token has 0 local experts.
 */
template <uint QTYPE>
inline void moe_down_weighted_reduce_impl(device const float     *moe_act        ,
					  device const uchar     *down_w         ,
					  device const int       *expert_ids     ,
					  device const float     *expert_weights ,
					  device float           *out            ,
					  constant MoeDownParams &p              ,
					  uint2 tgid                             ,
					  uint  sg                               ,
					  uint  lane                             ,
					  uint  n_sg                             )
{
	const uint r = tgid.x * n_sg + sg;
	const uint t = tgid.y;
	if (r >= p.d_model || t >= p.n_tokens)
		return;

	float acc = 0.0f;
	for (uint s = 0u; s < p.top_k; s++) {
		const uint tk = t * p.top_k + s;
		const int eid = expert_ids[tk];
		if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
			continue;
		const uint le = uint(eid) - p.exp_start;
		device const float *act  = moe_act + ulong(tk) * ulong(p.d_ff_exp);
		device const uchar *drow = down_w + ulong(le) * p.down_exp_stride + ulong(r) * ulong(p.down_row_bytes);
		const float dv = dot_quant_row_simd<QTYPE>(act, drow, p.d_ff_exp, lane);
		acc = fma(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[ulong(t) * ulong(p.d_model) + ulong(r)] = acc;
}

#define DEFINE_MOE_DOWN_KERNEL(NAME, QTYPE)                                           \
kernel void NAME(device const float     *moe_act        [[buffer(0)]],                \
		 device const uchar     *down_w         [[buffer(1)]],                \
		 device const int       *expert_ids     [[buffer(2)]],                \
		 device const float     *expert_weights [[buffer(3)]],                \
		 device float           *out            [[buffer(4)]],                \
		 constant MoeDownParams &p              [[buffer(5)]],                \
		 uint2 tgid                             [[threadgroup_position_in_grid]], \
		 uint  sg                               [[simdgroup_index_in_threadgroup]], \
		 uint  lane                             [[thread_index_in_simdgroup]], \
		 uint  n_sg                             [[simdgroups_per_threadgroup]]) \
{                                                                                     \
	moe_down_weighted_reduce_impl<QTYPE>(moe_act, down_w, expert_ids,             \
					     expert_weights, out, p,                  \
					     tgid, sg, lane, n_sg);                   \
}

DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_f32,    GGML_F32)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_f16,    GGML_F16)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_bf16,   GGML_BF16)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q4_0,   GGML_Q4_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_0,   GGML_Q5_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_1,   GGML_Q5_1)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q8_0,   GGML_Q8_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q4_k,   GGML_Q4_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_k,   GGML_Q5_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q6_k,   GGML_Q6_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq4_nl,     GGML_IQ4_NL)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_nvfp4,      GGML_NVFP4)

/* -------------------------------------------------------------------------- */
/* Metal 3.1 simdgroup_matrix GEMM: matmul_<type>_mma                          */
/*   Grid: (ceil(R / 64), ceil(n_tokens / 32), 1) TGs, 128 threads             */
/*   Y[m, r] = sum_k X[m, k] * W[r, k] (+ bias[r]); half operands (bfloat for  */
/*   BF16 weights), FP32 accumulation. Same buffer bindings as the scalar      */
/*   matmul_<type> kernels; selected for n_tokens >= kWmmaMinTokens.           */
/* -------------------------------------------------------------------------- */

template <uint QTYPE, typename T_MMA>
inline void matmul_ggml_mma_impl(device const float   *X,
				 device const uchar   *W,
				 device const float   *bias,
				 device float         *Y,
				 constant MatmulParams &p,
				 threadgroup float    *sh_C,
				 uint2                 tgid,
				 uint                  tid,
				 uint                  sg)
{
	const uint n0 = tgid.x * MMA_BN;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;

	threadgroup T_MMA *sh_A = (threadgroup T_MMA *)sh_C;
	threadgroup T_MMA *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const uchar *Wt = W + ulong(n0) * ulong(p.row_bytes);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, X, m0, k0, p.n_tokens, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_B, Wt, p.row_bytes, n_valid, k0, p.K, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<T_MMA>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, Y, bias, p.has_bias, acc, m0, n0, p.n_tokens, p.R,
				 sg_m, sg_n, tid);
}

#define DEFINE_MATMUL_GGML_MMA_KERNEL(NAME, QTYPE, T_MMA)                                    \
kernel void NAME(device const float    *X    [[buffer(0)]],                                  \
		 device const uchar    *W    [[buffer(1)]],                                  \
		 device const float    *bias [[buffer(2)]],                                  \
		 device float          *Y    [[buffer(3)]],                                  \
		 constant MatmulParams &p    [[buffer(4)]],                                  \
		 uint2 tgid                  [[threadgroup_position_in_grid]],               \
		 uint  tid                   [[thread_index_in_threadgroup]],                \
		 uint  sg                    [[simdgroup_index_in_threadgroup]])             \
{                                                                                            \
	threadgroup float sh_mem[MMA_SMEM_FLOATS];                                           \
	matmul_ggml_mma_impl<QTYPE, T_MMA>(X, W, bias, Y, p, sh_mem, tgid, tid, sg);         \
}

DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_f32_mma,    GGML_F32,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_f16_mma,    GGML_F16,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_bf16_mma,   GGML_BF16,   bfloat)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q4_0_mma,   GGML_Q4_0,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q5_0_mma,   GGML_Q5_0,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q5_1_mma,   GGML_Q5_1,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q8_0_mma,   GGML_Q8_0,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q4_k_mma,   GGML_Q4_K,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q5_k_mma,   GGML_Q5_K,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q6_k_mma,   GGML_Q6_K,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq4_nl_mma, GGML_IQ4_NL, half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_nvfp4_mma,  GGML_NVFP4,  half)

/* -------------------------------------------------------------------------- */
/* Token-grouped MoE GEMMs (indirect dispatch, one tile of <= 32 rows of one   */
/* local expert per threadgroup):                                              */
/*   moe_grouped_gate_up_swiglu_<type>_mma                                     */
/*     Grid: (ceil(d_ff_exp / 64), tile_count, 1) from moe_group_tokens        */
/*     sorted_act[row, c] = silu(gate[row, c]) * up[row, c]                    */
/*   moe_grouped_down_<type>_mma                                               */
/*     Grid: (ceil(d_model / 64), tile_count, 1)                               */
/*     sorted_out[row, c] = down[expert][c] . sorted_act[row]  (unweighted)    */
/* -------------------------------------------------------------------------- */

template <uint QTYPE, typename T_MMA>
inline void moe_grouped_gate_up_ggml_mma_impl(device const float             *sorted_x,
					      device const uchar             *gate_w,
					      device const uchar             *up_w,
					      device const MetalMoeTileDesc  *tile_map,
					      device float                   *sorted_act,
					      constant MetalMoeGroupedGgmlParams &p,
					      threadgroup float              *sh_mem,
					      uint2                           tgid,
					      uint                            tid,
					      uint                            sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup T_MMA *sh_A  = (threadgroup T_MMA *)sh_mem;
	threadgroup T_MMA *sh_Bg = sh_A + MMA_BM * MMA_LD;
	threadgroup T_MMA *sh_Bu = sh_Bg + MMA_BN * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *Xt = sorted_x + ulong(td.m_start) * ulong(p.K);
	device const uchar *Wg = gate_w + ulong(td.local_exp) * p.gate_exp_stride +
				 ulong(n0) * ulong(p.gate_row_bytes);
	device const uchar *Wu = up_w + p.up_base_offset + ulong(td.local_exp) * p.up_exp_stride +
				 ulong(n0) * ulong(p.up_row_bytes);

	simdgroup_float8x8 acc_g[2][4];
	simdgroup_float8x8 acc_u[2][4];
	metal_mma_zero_acc(acc_g);
	metal_mma_zero_acc(acc_u);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_Bg, Wg, p.gate_row_bytes, n_valid, k0, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_Bu, Wu, p.up_row_bytes, n_valid, k0, p.K, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep2<T_MMA>(sh_A, sh_Bg, sh_Bu, acc_g, acc_u, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_swiglu_store(sh_mem, sorted_act + ulong(td.m_start) * ulong(p.R),
					acc_g, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

template <uint QTYPE, typename T_MMA>
inline void moe_grouped_down_ggml_mma_impl(device const float             *sorted_act,
					   device const uchar             *down_w,
					   device const MetalMoeTileDesc  *tile_map,
					   device float                   *sorted_out,
					   constant MetalMoeGroupedGgmlParams &p,
					   threadgroup float              *sh_C,
					   uint2                           tgid,
					   uint                            tid,
					   uint                            sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup T_MMA *sh_A = (threadgroup T_MMA *)sh_C;
	threadgroup T_MMA *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *Xt = sorted_act + ulong(td.m_start) * ulong(p.K);
	device const uchar *Wd = down_w + ulong(td.local_exp) * p.gate_exp_stride +
				 ulong(n0) * ulong(p.gate_row_bytes);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_B, Wd, p.gate_row_bytes, n_valid, k0, p.K, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<T_MMA>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, sorted_out + ulong(td.m_start) * ulong(p.R), sorted_out, 0u,
				 acc, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

#define DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(SUFFIX, QTYPE, T_MMA)                                    \
kernel void moe_grouped_gate_up_swiglu_##SUFFIX##_mma(                                              \
		device const float                 *sorted_x   [[buffer(0)]],                       \
		device const uchar                 *gate_w     [[buffer(1)]],                       \
		device const uchar                 *up_w       [[buffer(2)]],                       \
		device const MetalMoeTileDesc      *tile_map   [[buffer(3)]],                       \
		device float                       *sorted_act [[buffer(4)]],                       \
		constant MetalMoeGroupedGgmlParams &p          [[buffer(5)]],                       \
		uint2 tgid                                      [[threadgroup_position_in_grid]],   \
		uint  tid                                       [[thread_index_in_threadgroup]],    \
		uint  sg                                        [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_GATE_UP_FLOATS];                                           \
	moe_grouped_gate_up_ggml_mma_impl<QTYPE, T_MMA>(sorted_x, gate_w, up_w, tile_map,            \
							sorted_act, p, sh_mem, tgid, tid, sg);       \
}                                                                                                    \
kernel void moe_grouped_down_##SUFFIX##_mma(                                                        \
		device const float                 *sorted_act [[buffer(0)]],                       \
		device const uchar                 *down_w     [[buffer(1)]],                       \
		device const MetalMoeTileDesc      *tile_map   [[buffer(2)]],                       \
		device float                       *sorted_out [[buffer(3)]],                       \
		constant MetalMoeGroupedGgmlParams &p          [[buffer(4)]],                       \
		uint2 tgid                                      [[threadgroup_position_in_grid]],   \
		uint  tid                                       [[thread_index_in_threadgroup]],    \
		uint  sg                                        [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_FLOATS];                                                   \
	moe_grouped_down_ggml_mma_impl<QTYPE, T_MMA>(sorted_act, down_w, tile_map, sorted_out,       \
						     p, sh_mem, tgid, tid, sg);                      \
}

DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(f32,    GGML_F32,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(f16,    GGML_F16,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(bf16,   GGML_BF16,   bfloat)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q4_0,   GGML_Q4_0,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q5_0,   GGML_Q5_0,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q5_1,   GGML_Q5_1,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q8_0,   GGML_Q8_0,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q4_k,   GGML_Q4_K,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q5_k,   GGML_Q5_K,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q6_k,   GGML_Q6_K,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq4_nl, GGML_IQ4_NL, half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(nvfp4,  GGML_NVFP4,  half)

/*
 * moe_grouped_gate_up_situ_<type>_mma:
 *   Grid: (ceil(d_ff_exp / 64), tile_count, 1) from moe_group_tokens
 *   Fused [2 * d_ff_exp, d_model] gate/up experts with per-expert output scale
 *   gu_scale[exp_start + local_exp] and the Inkling 2 SiTU activation.
 */
template <uint QTYPE, typename T_MMA>
inline void moe_grouped_gate_up_situ_ggml_mma_impl(device const float                     *sorted_x,
						   device const uchar                     *gate_up_w,
						   device const float                     *gu_scale,
						   device const MetalMoeTileDesc          *tile_map,
						   device float                           *sorted_act,
						   constant MetalMoeGroupedGgmlSituParams &p,
						   threadgroup float                      *sh_mem,
						   uint2                                   tgid,
						   uint                                    tid,
						   uint                                    sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup T_MMA *sh_A  = (threadgroup T_MMA *)sh_mem;
	threadgroup T_MMA *sh_Bg = sh_A + MMA_BM * MMA_LD;
	threadgroup T_MMA *sh_Bu = sh_Bg + MMA_BN * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *Xt = sorted_x + ulong(td.m_start) * ulong(p.K);
	device const uchar *Wg = gate_up_w + ulong(td.local_exp) * p.exp_stride +
				 ulong(n0) * ulong(p.row_bytes);
	device const uchar *Wu = Wg + p.up_base_offset;
	const float es = gu_scale[p.exp_start + td.local_exp];

	simdgroup_float8x8 acc_g[2][4];
	simdgroup_float8x8 acc_u[2][4];
	metal_mma_zero_acc(acc_g);
	metal_mma_zero_acc(acc_u);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_Bg, Wg, p.row_bytes, n_valid, k0, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_Bu, Wu, p.row_bytes, n_valid, k0, p.K, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep2<T_MMA>(sh_A, sh_Bg, sh_Bu, acc_g, acc_u, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_situ_store(sh_mem, sorted_act + ulong(td.m_start) * ulong(p.R),
				      acc_g, acc_u, es, p.beta, p.linear_beta,
				      0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

#define DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(SUFFIX, QTYPE, T_MMA)                                \
kernel void moe_grouped_gate_up_situ_##SUFFIX##_mma(                                                \
		device const float                     *sorted_x   [[buffer(0)]],                   \
		device const uchar                     *gate_up_w  [[buffer(1)]],                   \
		device const float                     *gu_scale   [[buffer(2)]],                   \
		device const MetalMoeTileDesc          *tile_map   [[buffer(3)]],                   \
		device float                           *sorted_act [[buffer(4)]],                   \
		constant MetalMoeGroupedGgmlSituParams &p          [[buffer(5)]],                   \
		uint2 tgid                                         [[threadgroup_position_in_grid]],\
		uint  tid                                          [[thread_index_in_threadgroup]], \
		uint  sg                                           [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_GATE_UP_FLOATS];                                           \
	moe_grouped_gate_up_situ_ggml_mma_impl<QTYPE, T_MMA>(sorted_x, gate_up_w, gu_scale,          \
							     tile_map, sorted_act, p, sh_mem,        \
							     tgid, tid, sg);                         \
}

DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(f32,    GGML_F32,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(f16,    GGML_F16,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(bf16,   GGML_BF16,   bfloat)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q4_0,   GGML_Q4_0,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q5_0,   GGML_Q5_0,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q5_1,   GGML_Q5_1,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q8_0,   GGML_Q8_0,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q4_k,   GGML_Q4_K,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q5_k,   GGML_Q5_K,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q6_k,   GGML_Q6_K,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq4_nl, GGML_IQ4_NL, half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(nvfp4,  GGML_NVFP4,  half)

#endif /* CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_GGML_METAL */
