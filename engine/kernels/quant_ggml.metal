/*
 * Cinder: engine/kernels/quant_ggml.metal
 *
 * 1-2 plane GGML block Metal 4 MSL kernels for 26 GGML types:
 *   F32 (0), F16 (1), Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7), Q8_0 (8),
 *   Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14),
 *   IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19), IQ4_NL (20), IQ3_S (21),
 *   IQ2_S (22), IQ4_XS (23), IQ1_M (29), BF16 (30), TQ1_0 (34), TQ2_0 (35),
 *   MXFP4 (39), NVFP4 (40)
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
inline void ggml_decode16<GGML_Q4_1>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 5) * 20ul;
	const half2 dm = *(device const half2 *)blk;
	const float d  = float(dm.x);
	const float m  = float(dm.y);
	device const ushort *qs = (device const ushort *)(blk + 4u);
	const uint sh = h * 4u;
	#pragma unroll
	for (uint i = 0u; i < 8u; i++) {
		const uint q16 = uint(qs[i]);
		v[2u * i]      = fma(d, float((q16 >> sh) & 0x0Fu), m);
		v[2u * i + 1u] = fma(d, float((q16 >> (8u + sh)) & 0x0Fu), m);
	}
}

template <>
inline void ggml_decode16<GGML_MXFP4>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 5) * 17ul;
	const float d = ggml_e8m0_to_fp32_half(uint(blk[0]));
	device const uchar *qs = blk + 1u;
	if (h == 0u) {
		#pragma unroll
		for (uint i = 0u; i < 16u; i++)
			v[i] = d * float(int(kvalues_nvfp4[qs[i] & 0x0Fu]));
	} else {
		#pragma unroll
		for (uint i = 0u; i < 16u; i++)
			v[i] = d * float(int(kvalues_nvfp4[qs[i] >> 4]));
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

/* -------------------------------------------------------------------------- */
/* Low-bit 256-element super-blocks: Q2_K (84 B), Q3_K (110 B), IQ3_XXS (98 B), */
/* IQ3_S (110 B), IQ4_XS (136 B)                                               */
/*                                                                            */
/* Every kernel family decodes these formats through one primitive,            */
/* ggml_lane_decode8<QTYPE>(blk, s, wa, wb): the 8 dequantized weights of the  */
/* s-th 8-element slice (s = 0..31, elements [8s, 8s + 8)) of one super-block, */
/* in element order, as two float4. A simdgroup walks a row one super-block    */
/* per step with lane = s (GEMV, MoE decode, scalar GEMM, embed_lookup); the   */
/* matrix-core tile loaders decode two adjacent slices per 16-element step.    */
/*                                                                            */
/* Layouts and arithmetic follow upstream ggml (dequantize_row_*) and          */
/* engine/ggml_dequant.cpp exactly. Block sizes of 98 and 110 bytes only keep  */
/* 2-byte alignment between blocks, so those formats read ushort at most; the  */
/* 84 and 136 byte formats may read uint.                                      */
/* -------------------------------------------------------------------------- */

/* Upstream ksigns_iq2xs: a 7-bit index expands to 8 sign bits (bit 7 is the even-parity bit); a set bit negates the element. */
constant uchar kIqSigns[128] = {
	  0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
	144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
	160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
	 48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
	192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
	 80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
	 96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
	240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

/* Upstream iq3xxs_grid: 256 codebook words of four unsigned magnitude bytes each (byte 0 is the lowest element). */
constant uint kIq3xxsGrid[256] = {
	0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
	0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
	0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
	0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
	0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
	0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
	0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
	0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
	0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
	0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
	0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
	0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
	0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
	0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
	0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
	0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
	0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
	0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
	0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
	0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
	0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
	0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
	0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
	0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
	0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
	0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
	0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
	0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
	0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
	0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
	0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
	0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

/* Upstream iq3s_grid: 512 codebook words, packed like kIq3xxsGrid. */
constant uint kIq3sGrid[512] = {
	0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
	0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
	0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
	0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
	0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
	0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
	0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
	0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
	0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
	0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
	0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
	0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
	0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
	0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
	0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
	0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
	0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
	0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
	0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
	0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
	0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
	0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
	0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
	0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
	0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
	0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
	0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
	0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
	0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
	0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
	0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
	0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
	0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
	0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
	0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
	0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
	0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
	0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
	0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
	0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
	0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
	0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
	0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
	0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
	0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
	0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
	0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
	0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
	0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
	0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
	0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
	0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
	0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
	0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
	0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
	0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
	0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
	0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
	0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
	0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
	0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
	0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
	0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
	0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

constant uint2 kIq2xxsGrid[256] = {
	uint2(0x08080808u, 0x08080808u), uint2(0x0808082bu, 0x08080808u), uint2(0x08081919u, 0x08080808u), uint2(0x08082b08u, 0x08080808u),
	uint2(0x08082b2bu, 0x08080808u), uint2(0x08190819u, 0x08080808u), uint2(0x08191908u, 0x08080808u), uint2(0x082b0808u, 0x08080808u),
	uint2(0x082b082bu, 0x08080808u), uint2(0x082b2b08u, 0x08080808u), uint2(0x082b2b2bu, 0x08080808u), uint2(0x19080819u, 0x08080808u),
	uint2(0x19081908u, 0x08080808u), uint2(0x19190808u, 0x08080808u), uint2(0x19192b08u, 0x08080808u), uint2(0x192b0819u, 0x08080808u),
	uint2(0x192b1908u, 0x08080808u), uint2(0x2b080808u, 0x08080808u), uint2(0x2b08082bu, 0x08080808u), uint2(0x2b082b2bu, 0x08080808u),
	uint2(0x2b2b082bu, 0x08080808u), uint2(0x08080819u, 0x08080819u), uint2(0x08081908u, 0x08080819u), uint2(0x08190808u, 0x08080819u),
	uint2(0x08191919u, 0x08080819u), uint2(0x19080808u, 0x08080819u), uint2(0x2b081908u, 0x08080819u), uint2(0x2b192b08u, 0x08080819u),
	uint2(0x08080808u, 0x0808082bu), uint2(0x0808082bu, 0x0808082bu), uint2(0x082b082bu, 0x0808082bu), uint2(0x2b08082bu, 0x0808082bu),
	uint2(0x08080819u, 0x08081908u), uint2(0x08081908u, 0x08081908u), uint2(0x08190808u, 0x08081908u), uint2(0x082b0819u, 0x08081908u),
	uint2(0x082b1908u, 0x08081908u), uint2(0x19080808u, 0x08081908u), uint2(0x1908082bu, 0x08081908u), uint2(0x19082b08u, 0x08081908u),
	uint2(0x192b0808u, 0x08081908u), uint2(0x2b080819u, 0x08081908u), uint2(0x2b081908u, 0x08081908u), uint2(0x2b190808u, 0x08081908u),
	uint2(0x2b2b1908u, 0x08081908u), uint2(0x08080808u, 0x08081919u), uint2(0x0808082bu, 0x08081919u), uint2(0x08082b08u, 0x08081919u),
	uint2(0x082b0808u, 0x08081919u), uint2(0x1908192bu, 0x08081919u), uint2(0x192b2b19u, 0x08081919u), uint2(0x2b080808u, 0x08081919u),
	uint2(0x2b190819u, 0x08081919u), uint2(0x08082b19u, 0x0808192bu), uint2(0x08190808u, 0x0808192bu), uint2(0x19080808u, 0x0808192bu),
	uint2(0x2b081908u, 0x0808192bu), uint2(0x2b2b1908u, 0x0808192bu), uint2(0x08080808u, 0x08082b08u), uint2(0x08081919u, 0x08082b08u),
	uint2(0x08082b08u, 0x08082b08u), uint2(0x08191908u, 0x08082b08u), uint2(0x082b2b08u, 0x08082b08u), uint2(0x19080819u, 0x08082b08u),
	uint2(0x19081908u, 0x08082b08u), uint2(0x19190808u, 0x08082b08u), uint2(0x1919082bu, 0x08082b08u), uint2(0x2b082b08u, 0x08082b08u),
	uint2(0x08081908u, 0x08082b19u), uint2(0x19080808u, 0x08082b19u), uint2(0x0808082bu, 0x08082b2bu), uint2(0x08191908u, 0x08082b2bu),
	uint2(0x08080819u, 0x08190808u), uint2(0x08081908u, 0x08190808u), uint2(0x08190808u, 0x08190808u), uint2(0x082b0819u, 0x08190808u),
	uint2(0x19080808u, 0x08190808u), uint2(0x192b0808u, 0x08190808u), uint2(0x2b081908u, 0x08190808u), uint2(0x2b190808u, 0x08190808u),
	uint2(0x2b191919u, 0x08190808u), uint2(0x08080808u, 0x08190819u), uint2(0x08082b08u, 0x08190819u), uint2(0x082b0808u, 0x08190819u),
	uint2(0x19190808u, 0x08190819u), uint2(0x19192b2bu, 0x08190819u), uint2(0x2b080808u, 0x08190819u), uint2(0x082b1908u, 0x0819082bu),
	uint2(0x19081919u, 0x0819082bu), uint2(0x08080808u, 0x08191908u), uint2(0x08082b08u, 0x08191908u), uint2(0x082b0808u, 0x08191908u),
	uint2(0x082b1919u, 0x08191908u), uint2(0x19082b19u, 0x08191908u), uint2(0x2b080808u, 0x08191908u), uint2(0x08192b08u, 0x08191919u),
	uint2(0x192b082bu, 0x08191919u), uint2(0x08080808u, 0x0819192bu), uint2(0x0819192bu, 0x0819192bu), uint2(0x08080819u, 0x08192b08u),
	uint2(0x08081908u, 0x08192b08u), uint2(0x08190808u, 0x08192b08u), uint2(0x19080808u, 0x08192b08u), uint2(0x2b080819u, 0x08192b08u),
	uint2(0x08080808u, 0x08192b19u), uint2(0x08081919u, 0x08192b19u), uint2(0x2b2b0808u, 0x08192b19u), uint2(0x19190819u, 0x08192b2bu),
	uint2(0x08080808u, 0x082b0808u), uint2(0x0808082bu, 0x082b0808u), uint2(0x08082b2bu, 0x082b0808u), uint2(0x19081908u, 0x082b0808u),
	uint2(0x192b0819u, 0x082b0808u), uint2(0x2b080808u, 0x082b0808u), uint2(0x2b08082bu, 0x082b0808u), uint2(0x082b2b19u, 0x082b0819u),
	uint2(0x19082b08u, 0x082b0819u), uint2(0x08080808u, 0x082b082bu), uint2(0x0808082bu, 0x082b082bu), uint2(0x08080819u, 0x082b1908u),
	uint2(0x08081908u, 0x082b1908u), uint2(0x08190808u, 0x082b1908u), uint2(0x19080808u, 0x082b1908u), uint2(0x1919192bu, 0x082b1908u),
	uint2(0x08080808u, 0x082b1919u), uint2(0x19080819u, 0x082b1919u), uint2(0x192b1908u, 0x082b1919u), uint2(0x2b190808u, 0x082b192bu),
	uint2(0x08082b08u, 0x082b2b08u), uint2(0x082b0808u, 0x082b2b08u), uint2(0x2b191908u, 0x082b2b08u), uint2(0x19081908u, 0x082b2b2bu),
	uint2(0x08080819u, 0x19080808u), uint2(0x08081908u, 0x19080808u), uint2(0x08190808u, 0x19080808u), uint2(0x08192b08u, 0x19080808u),
	uint2(0x082b0819u, 0x19080808u), uint2(0x082b1908u, 0x19080808u), uint2(0x19080808u, 0x19080808u), uint2(0x19082b08u, 0x19080808u),
	uint2(0x1919192bu, 0x19080808u), uint2(0x192b0808u, 0x19080808u), uint2(0x2b080819u, 0x19080808u), uint2(0x2b081908u, 0x19080808u),
	uint2(0x2b190808u, 0x19080808u), uint2(0x08080808u, 0x19080819u), uint2(0x082b0808u, 0x19080819u), uint2(0x192b0819u, 0x19080819u),
	uint2(0x2b080808u, 0x19080819u), uint2(0x2b081919u, 0x19080819u), uint2(0x08080819u, 0x1908082bu), uint2(0x08190808u, 0x1908082bu),
	uint2(0x19082b08u, 0x1908082bu), uint2(0x1919192bu, 0x1908082bu), uint2(0x192b2b08u, 0x1908082bu), uint2(0x08080808u, 0x19081908u),
	uint2(0x08082b08u, 0x19081908u), uint2(0x082b0808u, 0x19081908u), uint2(0x2b080808u, 0x19081908u), uint2(0x2b192b19u, 0x19081908u),
	uint2(0x0819082bu, 0x19081919u), uint2(0x082b1908u, 0x19081919u), uint2(0x08080808u, 0x1908192bu), uint2(0x08080819u, 0x19082b08u),
	uint2(0x08081908u, 0x19082b08u), uint2(0x08190808u, 0x19082b08u), uint2(0x19080808u, 0x19082b08u), uint2(0x19081919u, 0x19082b08u),
	uint2(0x08080808u, 0x19082b19u), uint2(0x19192b08u, 0x19082b19u), uint2(0x192b0819u, 0x19082b19u), uint2(0x2b08082bu, 0x19082b19u),
	uint2(0x19081919u, 0x19082b2bu), uint2(0x2b190808u, 0x19082b2bu), uint2(0x08080808u, 0x19190808u), uint2(0x08082b08u, 0x19190808u),
	uint2(0x08190819u, 0x19190808u), uint2(0x08192b19u, 0x19190808u), uint2(0x082b0808u, 0x19190808u), uint2(0x2b080808u, 0x19190808u),
	uint2(0x2b082b08u, 0x19190808u), uint2(0x08081908u, 0x19190819u), uint2(0x1908082bu, 0x19190819u), uint2(0x2b2b1908u, 0x19190819u),
	uint2(0x2b190819u, 0x1919082bu), uint2(0x2b190808u, 0x19191908u), uint2(0x2b19082bu, 0x19191908u), uint2(0x08082b2bu, 0x19191919u),
	uint2(0x08080819u, 0x1919192bu), uint2(0x19191908u, 0x1919192bu), uint2(0x08080808u, 0x19192b08u), uint2(0x08190819u, 0x19192b08u),
	uint2(0x08192b19u, 0x19192b08u), uint2(0x192b1908u, 0x19192b08u), uint2(0x19080808u, 0x19192b19u), uint2(0x08082b08u, 0x19192b2bu),
	uint2(0x08081908u, 0x192b0808u), uint2(0x08190808u, 0x192b0808u), uint2(0x19080808u, 0x192b0808u), uint2(0x192b2b08u, 0x192b0808u),
	uint2(0x08080808u, 0x192b0819u), uint2(0x19191919u, 0x192b0819u), uint2(0x08192b08u, 0x192b082bu), uint2(0x192b0808u, 0x192b082bu),
	uint2(0x08080808u, 0x192b1908u), uint2(0x08081919u, 0x192b1908u), uint2(0x08190808u, 0x192b1919u), uint2(0x0819082bu, 0x192b1919u),
	uint2(0x2b081908u, 0x192b1919u), uint2(0x1908082bu, 0x192b2b08u), uint2(0x08080808u, 0x2b080808u), uint2(0x0808082bu, 0x2b080808u),
	uint2(0x08082b2bu, 0x2b080808u), uint2(0x19080819u, 0x2b080808u), uint2(0x2b08082bu, 0x2b080808u), uint2(0x08081908u, 0x2b080819u),
	uint2(0x08192b08u, 0x2b080819u), uint2(0x19080808u, 0x2b080819u), uint2(0x08190819u, 0x2b08082bu), uint2(0x08080819u, 0x2b081908u),
	uint2(0x08081908u, 0x2b081908u), uint2(0x08190808u, 0x2b081908u), uint2(0x08191919u, 0x2b081908u), uint2(0x19080808u, 0x2b081908u),
	uint2(0x192b0808u, 0x2b081908u), uint2(0x08080808u, 0x2b081919u), uint2(0x1908192bu, 0x2b081919u), uint2(0x2b191908u, 0x2b081919u),
	uint2(0x08082b19u, 0x2b08192bu), uint2(0x19080808u, 0x2b08192bu), uint2(0x192b0808u, 0x2b08192bu), uint2(0x0808082bu, 0x2b082b08u),
	uint2(0x08081908u, 0x2b082b19u), uint2(0x08190819u, 0x2b082b2bu), uint2(0x08081908u, 0x2b190808u), uint2(0x08190808u, 0x2b190808u),
	uint2(0x082b1908u, 0x2b190808u), uint2(0x19080808u, 0x2b190808u), uint2(0x2b2b0819u, 0x2b190808u), uint2(0x0819192bu, 0x2b190819u),
	uint2(0x2b080808u, 0x2b190819u), uint2(0x19081919u, 0x2b19082bu), uint2(0x08080808u, 0x2b191908u), uint2(0x082b082bu, 0x2b191908u),
	uint2(0x19081908u, 0x2b191908u), uint2(0x19190819u, 0x2b191919u), uint2(0x2b080819u, 0x2b192b08u), uint2(0x082b0808u, 0x2b192b19u),
	uint2(0x0808082bu, 0x2b2b0808u), uint2(0x19190808u, 0x2b2b0808u), uint2(0x2b081919u, 0x2b2b0808u), uint2(0x08082b19u, 0x2b2b0819u),
	uint2(0x08080808u, 0x2b2b082bu), uint2(0x08192b08u, 0x2b2b1908u), uint2(0x19190808u, 0x2b2b2b08u), uint2(0x08081908u, 0x2b2b2b19u),
};

constant uint2 kIq2xsGrid[512] = {
	uint2(0x08080808u, 0x08080808u), uint2(0x0808082bu, 0x08080808u), uint2(0x08081919u, 0x08080808u), uint2(0x08082b08u, 0x08080808u),
	uint2(0x08082b2bu, 0x08080808u), uint2(0x08190819u, 0x08080808u), uint2(0x08191908u, 0x08080808u), uint2(0x0819192bu, 0x08080808u),
	uint2(0x08192b19u, 0x08080808u), uint2(0x082b0808u, 0x08080808u), uint2(0x082b082bu, 0x08080808u), uint2(0x082b1919u, 0x08080808u),
	uint2(0x082b2b08u, 0x08080808u), uint2(0x19080819u, 0x08080808u), uint2(0x19081908u, 0x08080808u), uint2(0x1908192bu, 0x08080808u),
	uint2(0x19082b19u, 0x08080808u), uint2(0x19190808u, 0x08080808u), uint2(0x1919082bu, 0x08080808u), uint2(0x19191919u, 0x08080808u),
	uint2(0x19192b08u, 0x08080808u), uint2(0x192b0819u, 0x08080808u), uint2(0x192b1908u, 0x08080808u), uint2(0x2b080808u, 0x08080808u),
	uint2(0x2b08082bu, 0x08080808u), uint2(0x2b081919u, 0x08080808u), uint2(0x2b082b08u, 0x08080808u), uint2(0x2b190819u, 0x08080808u),
	uint2(0x2b191908u, 0x08080808u), uint2(0x2b192b19u, 0x08080808u), uint2(0x2b2b0808u, 0x08080808u), uint2(0x08080819u, 0x08080819u),
	uint2(0x08081908u, 0x08080819u), uint2(0x0808192bu, 0x08080819u), uint2(0x08082b19u, 0x08080819u), uint2(0x08190808u, 0x08080819u),
	uint2(0x0819082bu, 0x08080819u), uint2(0x08191919u, 0x08080819u), uint2(0x08192b08u, 0x08080819u), uint2(0x08192b2bu, 0x08080819u),
	uint2(0x082b0819u, 0x08080819u), uint2(0x082b1908u, 0x08080819u), uint2(0x19080808u, 0x08080819u), uint2(0x1908082bu, 0x08080819u),
	uint2(0x19081919u, 0x08080819u), uint2(0x19082b08u, 0x08080819u), uint2(0x19190819u, 0x08080819u), uint2(0x19191908u, 0x08080819u),
	uint2(0x192b0808u, 0x08080819u), uint2(0x192b2b08u, 0x08080819u), uint2(0x2b080819u, 0x08080819u), uint2(0x2b081908u, 0x08080819u),
	uint2(0x2b190808u, 0x08080819u), uint2(0x08080808u, 0x0808082bu), uint2(0x0808082bu, 0x0808082bu), uint2(0x08081919u, 0x0808082bu),
	uint2(0x08082b08u, 0x0808082bu), uint2(0x08190819u, 0x0808082bu), uint2(0x08191908u, 0x0808082bu), uint2(0x082b0808u, 0x0808082bu),
	uint2(0x19080819u, 0x0808082bu), uint2(0x19081908u, 0x0808082bu), uint2(0x19190808u, 0x0808082bu), uint2(0x19191919u, 0x0808082bu),
	uint2(0x2b080808u, 0x0808082bu), uint2(0x2b082b2bu, 0x0808082bu), uint2(0x08080819u, 0x08081908u), uint2(0x08081908u, 0x08081908u),
	uint2(0x0808192bu, 0x08081908u), uint2(0x08082b19u, 0x08081908u), uint2(0x08190808u, 0x08081908u), uint2(0x0819082bu, 0x08081908u),
	uint2(0x08191919u, 0x08081908u), uint2(0x08192b08u, 0x08081908u), uint2(0x082b0819u, 0x08081908u), uint2(0x082b1908u, 0x08081908u),
	uint2(0x19080808u, 0x08081908u), uint2(0x1908082bu, 0x08081908u), uint2(0x19081919u, 0x08081908u), uint2(0x19082b08u, 0x08081908u),
	uint2(0x19190819u, 0x08081908u), uint2(0x19191908u, 0x08081908u), uint2(0x1919192bu, 0x08081908u), uint2(0x192b0808u, 0x08081908u),
	uint2(0x2b080819u, 0x08081908u), uint2(0x2b081908u, 0x08081908u), uint2(0x2b190808u, 0x08081908u), uint2(0x08080808u, 0x08081919u),
	uint2(0x0808082bu, 0x08081919u), uint2(0x08081919u, 0x08081919u), uint2(0x08082b08u, 0x08081919u), uint2(0x08190819u, 0x08081919u),
	uint2(0x08191908u, 0x08081919u), uint2(0x082b0808u, 0x08081919u), uint2(0x19080819u, 0x08081919u), uint2(0x19081908u, 0x08081919u),
	uint2(0x19190808u, 0x08081919u), uint2(0x192b0819u, 0x08081919u), uint2(0x2b080808u, 0x08081919u), uint2(0x08080819u, 0x0808192bu),
	uint2(0x08081908u, 0x0808192bu), uint2(0x08190808u, 0x0808192bu), uint2(0x082b192bu, 0x0808192bu), uint2(0x19080808u, 0x0808192bu),
	uint2(0x1908082bu, 0x0808192bu), uint2(0x2b081908u, 0x0808192bu), uint2(0x08080808u, 0x08082b08u), uint2(0x0808082bu, 0x08082b08u),
	uint2(0x08081919u, 0x08082b08u), uint2(0x08082b08u, 0x08082b08u), uint2(0x08082b2bu, 0x08082b08u), uint2(0x08190819u, 0x08082b08u),
	uint2(0x08191908u, 0x08082b08u), uint2(0x082b0808u, 0x08082b08u), uint2(0x082b1919u, 0x08082b08u), uint2(0x19080819u, 0x08082b08u),
	uint2(0x19081908u, 0x08082b08u), uint2(0x19190808u, 0x08082b08u), uint2(0x19192b08u, 0x08082b08u), uint2(0x2b080808u, 0x08082b08u),
	uint2(0x2b2b0808u, 0x08082b08u), uint2(0x2b2b2b2bu, 0x08082b08u), uint2(0x08080819u, 0x08082b19u), uint2(0x08081908u, 0x08082b19u),
	uint2(0x08190808u, 0x08082b19u), uint2(0x19080808u, 0x08082b19u), uint2(0x2b080819u, 0x08082b19u), uint2(0x2b082b19u, 0x08082b19u),
	uint2(0x08080808u, 0x08082b2bu), uint2(0x082b0808u, 0x08082b2bu), uint2(0x082b2b08u, 0x08082b2bu), uint2(0x2b19192bu, 0x08082b2bu),
	uint2(0x2b2b0808u, 0x08082b2bu), uint2(0x08080819u, 0x08190808u), uint2(0x08081908u, 0x08190808u), uint2(0x0808192bu, 0x08190808u),
	uint2(0x08082b19u, 0x08190808u), uint2(0x08190808u, 0x08190808u), uint2(0x0819082bu, 0x08190808u), uint2(0x08191919u, 0x08190808u),
	uint2(0x08192b08u, 0x08190808u), uint2(0x082b0819u, 0x08190808u), uint2(0x082b1908u, 0x08190808u), uint2(0x19080808u, 0x08190808u),
	uint2(0x1908082bu, 0x08190808u), uint2(0x19081919u, 0x08190808u), uint2(0x19082b08u, 0x08190808u), uint2(0x19190819u, 0x08190808u),
	uint2(0x19191908u, 0x08190808u), uint2(0x192b0808u, 0x08190808u), uint2(0x192b2b2bu, 0x08190808u), uint2(0x2b080819u, 0x08190808u),
	uint2(0x2b081908u, 0x08190808u), uint2(0x2b190808u, 0x08190808u), uint2(0x08080808u, 0x08190819u), uint2(0x0808082bu, 0x08190819u),
	uint2(0x08081919u, 0x08190819u), uint2(0x08082b08u, 0x08190819u), uint2(0x08190819u, 0x08190819u), uint2(0x08191908u, 0x08190819u),
	uint2(0x082b0808u, 0x08190819u), uint2(0x19080819u, 0x08190819u), uint2(0x19081908u, 0x08190819u), uint2(0x19190808u, 0x08190819u),
	uint2(0x2b080808u, 0x08190819u), uint2(0x2b191908u, 0x08190819u), uint2(0x2b19192bu, 0x08190819u), uint2(0x08080819u, 0x0819082bu),
	uint2(0x08081908u, 0x0819082bu), uint2(0x0808192bu, 0x0819082bu), uint2(0x08190808u, 0x0819082bu), uint2(0x19080808u, 0x0819082bu),
	uint2(0x192b0808u, 0x0819082bu), uint2(0x08080808u, 0x08191908u), uint2(0x0808082bu, 0x08191908u), uint2(0x08081919u, 0x08191908u),
	uint2(0x08082b08u, 0x08191908u), uint2(0x08190819u, 0x08191908u), uint2(0x08191908u, 0x08191908u), uint2(0x082b0808u, 0x08191908u),
	uint2(0x19080819u, 0x08191908u), uint2(0x19081908u, 0x08191908u), uint2(0x19082b19u, 0x08191908u), uint2(0x19190808u, 0x08191908u),
	uint2(0x192b1908u, 0x08191908u), uint2(0x2b080808u, 0x08191908u), uint2(0x08080819u, 0x08191919u), uint2(0x08081908u, 0x08191919u),
	uint2(0x08190808u, 0x08191919u), uint2(0x19080808u, 0x08191919u), uint2(0x08080808u, 0x0819192bu), uint2(0x08191908u, 0x0819192bu),
	uint2(0x19082b19u, 0x0819192bu), uint2(0x08080819u, 0x08192b08u), uint2(0x08081908u, 0x08192b08u), uint2(0x08190808u, 0x08192b08u),
	uint2(0x0819082bu, 0x08192b08u), uint2(0x19080808u, 0x08192b08u), uint2(0x19191908u, 0x08192b08u), uint2(0x2b08192bu, 0x08192b08u),
	uint2(0x08080808u, 0x08192b19u), uint2(0x08081919u, 0x08192b19u), uint2(0x192b192bu, 0x08192b19u), uint2(0x19190819u, 0x08192b2bu),
	uint2(0x2b2b2b19u, 0x08192b2bu), uint2(0x08080808u, 0x082b0808u), uint2(0x0808082bu, 0x082b0808u), uint2(0x08081919u, 0x082b0808u),
	uint2(0x08082b08u, 0x082b0808u), uint2(0x08082b2bu, 0x082b0808u), uint2(0x08190819u, 0x082b0808u), uint2(0x08191908u, 0x082b0808u),
	uint2(0x082b0808u, 0x082b0808u), uint2(0x19080819u, 0x082b0808u), uint2(0x19081908u, 0x082b0808u), uint2(0x19190808u, 0x082b0808u),
	uint2(0x2b080808u, 0x082b0808u), uint2(0x2b2b0808u, 0x082b0808u), uint2(0x08080819u, 0x082b0819u), uint2(0x08081908u, 0x082b0819u),
	uint2(0x08190808u, 0x082b0819u), uint2(0x19080808u, 0x082b0819u), uint2(0x19082b08u, 0x082b0819u), uint2(0x192b1919u, 0x082b0819u),
	uint2(0x08080808u, 0x082b082bu), uint2(0x082b082bu, 0x082b082bu), uint2(0x2b080808u, 0x082b082bu), uint2(0x2b2b2b08u, 0x082b082bu),
	uint2(0x08080819u, 0x082b1908u), uint2(0x08081908u, 0x082b1908u), uint2(0x08190808u, 0x082b1908u), uint2(0x082b2b19u, 0x082b1908u),
	uint2(0x19080808u, 0x082b1908u), uint2(0x08080808u, 0x082b1919u), uint2(0x19080819u, 0x082b1919u), uint2(0x1919082bu, 0x082b1919u),
	uint2(0x2b192b19u, 0x082b1919u), uint2(0x08080819u, 0x082b192bu), uint2(0x08192b2bu, 0x082b192bu), uint2(0x2b2b192bu, 0x082b192bu),
	uint2(0x08080808u, 0x082b2b08u), uint2(0x08082b08u, 0x082b2b08u), uint2(0x08082b2bu, 0x082b2b08u), uint2(0x082b0808u, 0x082b2b08u),
	uint2(0x19191919u, 0x082b2b08u), uint2(0x2b082b08u, 0x082b2b08u), uint2(0x2b2b082bu, 0x082b2b08u), uint2(0x192b2b08u, 0x082b2b19u),
	uint2(0x2b190808u, 0x082b2b19u), uint2(0x08082b08u, 0x082b2b2bu), uint2(0x082b0808u, 0x082b2b2bu), uint2(0x2b08082bu, 0x082b2b2bu),
	uint2(0x2b082b08u, 0x082b2b2bu), uint2(0x2b082b2bu, 0x082b2b2bu), uint2(0x08080819u, 0x19080808u), uint2(0x08081908u, 0x19080808u),
	uint2(0x0808192bu, 0x19080808u), uint2(0x08082b19u, 0x19080808u), uint2(0x08190808u, 0x19080808u), uint2(0x0819082bu, 0x19080808u),
	uint2(0x08191919u, 0x19080808u), uint2(0x08192b08u, 0x19080808u), uint2(0x082b0819u, 0x19080808u), uint2(0x082b1908u, 0x19080808u),
	uint2(0x19080808u, 0x19080808u), uint2(0x1908082bu, 0x19080808u), uint2(0x19081919u, 0x19080808u), uint2(0x19082b08u, 0x19080808u),
	uint2(0x19082b2bu, 0x19080808u), uint2(0x19190819u, 0x19080808u), uint2(0x19191908u, 0x19080808u), uint2(0x192b0808u, 0x19080808u),
	uint2(0x192b1919u, 0x19080808u), uint2(0x2b080819u, 0x19080808u), uint2(0x2b081908u, 0x19080808u), uint2(0x2b190808u, 0x19080808u),
	uint2(0x08080808u, 0x19080819u), uint2(0x0808082bu, 0x19080819u), uint2(0x08081919u, 0x19080819u), uint2(0x08082b08u, 0x19080819u),
	uint2(0x08190819u, 0x19080819u), uint2(0x08191908u, 0x19080819u), uint2(0x082b0808u, 0x19080819u), uint2(0x19080819u, 0x19080819u),
	uint2(0x19081908u, 0x19080819u), uint2(0x19190808u, 0x19080819u), uint2(0x2b080808u, 0x19080819u), uint2(0x2b081919u, 0x19080819u),
	uint2(0x2b2b082bu, 0x19080819u), uint2(0x08080819u, 0x1908082bu), uint2(0x08081908u, 0x1908082bu), uint2(0x08190808u, 0x1908082bu),
	uint2(0x0819082bu, 0x1908082bu), uint2(0x082b2b19u, 0x1908082bu), uint2(0x19080808u, 0x1908082bu), uint2(0x08080808u, 0x19081908u),
	uint2(0x0808082bu, 0x19081908u), uint2(0x08081919u, 0x19081908u), uint2(0x08082b08u, 0x19081908u), uint2(0x08190819u, 0x19081908u),
	uint2(0x08191908u, 0x19081908u), uint2(0x08192b19u, 0x19081908u), uint2(0x082b0808u, 0x19081908u), uint2(0x19080819u, 0x19081908u),
	uint2(0x19081908u, 0x19081908u), uint2(0x19190808u, 0x19081908u), uint2(0x2b080808u, 0x19081908u), uint2(0x2b191908u, 0x19081908u),
	uint2(0x08080819u, 0x19081919u), uint2(0x08081908u, 0x19081919u), uint2(0x08190808u, 0x19081919u), uint2(0x082b1908u, 0x19081919u),
	uint2(0x19080808u, 0x19081919u), uint2(0x2b192b2bu, 0x19081919u), uint2(0x08080808u, 0x1908192bu), uint2(0x08082b2bu, 0x1908192bu),
	uint2(0x19081908u, 0x1908192bu), uint2(0x19190808u, 0x1908192bu), uint2(0x08080819u, 0x19082b08u), uint2(0x08081908u, 0x19082b08u),
	uint2(0x08190808u, 0x19082b08u), uint2(0x19080808u, 0x19082b08u), uint2(0x19081919u, 0x19082b08u), uint2(0x19191908u, 0x19082b08u),
	uint2(0x192b082bu, 0x19082b08u), uint2(0x08080808u, 0x19082b19u), uint2(0x08190819u, 0x19082b19u), uint2(0x19081908u, 0x19082b19u),
	uint2(0x19190808u, 0x19082b19u), uint2(0x192b2b19u, 0x19082b19u), uint2(0x08081908u, 0x19082b2bu), uint2(0x08080808u, 0x19190808u),
	uint2(0x0808082bu, 0x19190808u), uint2(0x08081919u, 0x19190808u), uint2(0x08082b08u, 0x19190808u), uint2(0x08190819u, 0x19190808u),
	uint2(0x08191908u, 0x19190808u), uint2(0x082b0808u, 0x19190808u), uint2(0x082b2b08u, 0x19190808u), uint2(0x19080819u, 0x19190808u),
	uint2(0x19081908u, 0x19190808u), uint2(0x19190808u, 0x19190808u), uint2(0x2b080808u, 0x19190808u), uint2(0x08080819u, 0x19190819u),
	uint2(0x08081908u, 0x19190819u), uint2(0x08190808u, 0x19190819u), uint2(0x08191919u, 0x19190819u), uint2(0x19080808u, 0x19190819u),
	uint2(0x1908082bu, 0x19190819u), uint2(0x08080808u, 0x1919082bu), uint2(0x19081908u, 0x1919082bu), uint2(0x2b2b2b2bu, 0x1919082bu),
	uint2(0x08080819u, 0x19191908u), uint2(0x08081908u, 0x19191908u), uint2(0x08190808u, 0x19191908u), uint2(0x082b0819u, 0x19191908u),
	uint2(0x19080808u, 0x19191908u), uint2(0x192b0808u, 0x19191908u), uint2(0x2b080819u, 0x19191908u), uint2(0x2b2b0819u, 0x19191908u),
	uint2(0x08080808u, 0x19191919u), uint2(0x08082b08u, 0x19191919u), uint2(0x2b080808u, 0x19191919u), uint2(0x2b082b08u, 0x19191919u),
	uint2(0x082b0819u, 0x1919192bu), uint2(0x192b2b08u, 0x1919192bu), uint2(0x2b2b0819u, 0x1919192bu), uint2(0x08080808u, 0x19192b08u),
	uint2(0x08191908u, 0x19192b08u), uint2(0x19080819u, 0x19192b08u), uint2(0x19190808u, 0x19192b08u), uint2(0x2b192b19u, 0x19192b08u),
	uint2(0x08192b2bu, 0x19192b19u), uint2(0x19080808u, 0x19192b19u), uint2(0x1908082bu, 0x19192b19u), uint2(0x2b081919u, 0x19192b2bu),
	uint2(0x08080819u, 0x192b0808u), uint2(0x08081908u, 0x192b0808u), uint2(0x08190808u, 0x192b0808u), uint2(0x19080808u, 0x192b0808u),
	uint2(0x19191908u, 0x192b0808u), uint2(0x192b082bu, 0x192b0808u), uint2(0x2b08192bu, 0x192b0808u), uint2(0x2b2b2b19u, 0x192b0808u),
	uint2(0x08080808u, 0x192b0819u), uint2(0x082b1908u, 0x192b082bu), uint2(0x19082b2bu, 0x192b082bu), uint2(0x2b19082bu, 0x192b082bu),
	uint2(0x08080808u, 0x192b1908u), uint2(0x0819192bu, 0x192b1908u), uint2(0x08190808u, 0x192b1919u), uint2(0x19080808u, 0x192b1919u),
	uint2(0x19081919u, 0x192b1919u), uint2(0x2b2b1908u, 0x192b1919u), uint2(0x08080819u, 0x192b2b08u), uint2(0x192b2b2bu, 0x192b2b08u),
	uint2(0x082b1919u, 0x192b2b19u), uint2(0x0808192bu, 0x192b2b2bu), uint2(0x19191908u, 0x192b2b2bu), uint2(0x192b082bu, 0x192b2b2bu),
	uint2(0x08080808u, 0x2b080808u), uint2(0x0808082bu, 0x2b080808u), uint2(0x08081919u, 0x2b080808u), uint2(0x08082b08u, 0x2b080808u),
	uint2(0x08190819u, 0x2b080808u), uint2(0x08191908u, 0x2b080808u), uint2(0x082b0808u, 0x2b080808u), uint2(0x082b2b2bu, 0x2b080808u),
	uint2(0x19080819u, 0x2b080808u), uint2(0x19081908u, 0x2b080808u), uint2(0x19190808u, 0x2b080808u), uint2(0x2b080808u, 0x2b080808u),
	uint2(0x2b08082bu, 0x2b080808u), uint2(0x2b2b2b08u, 0x2b080808u), uint2(0x2b2b2b2bu, 0x2b080808u), uint2(0x08080819u, 0x2b080819u),
	uint2(0x08081908u, 0x2b080819u), uint2(0x0808192bu, 0x2b080819u), uint2(0x08190808u, 0x2b080819u), uint2(0x19080808u, 0x2b080819u),
	uint2(0x19190819u, 0x2b080819u), uint2(0x19192b19u, 0x2b080819u), uint2(0x08080808u, 0x2b08082bu), uint2(0x082b0808u, 0x2b08082bu),
	uint2(0x2b080808u, 0x2b08082bu), uint2(0x2b08082bu, 0x2b08082bu), uint2(0x2b2b0808u, 0x2b08082bu), uint2(0x2b2b2b08u, 0x2b08082bu),
	uint2(0x08080819u, 0x2b081908u), uint2(0x08081908u, 0x2b081908u), uint2(0x08190808u, 0x2b081908u), uint2(0x0819082bu, 0x2b081908u),
	uint2(0x08191919u, 0x2b081908u), uint2(0x19080808u, 0x2b081908u), uint2(0x192b0808u, 0x2b081908u), uint2(0x2b082b19u, 0x2b081908u),
	uint2(0x08080808u, 0x2b081919u), uint2(0x19081908u, 0x2b081919u), uint2(0x2b2b1919u, 0x2b081919u), uint2(0x08192b08u, 0x2b08192bu),
	uint2(0x192b2b2bu, 0x2b08192bu), uint2(0x08080808u, 0x2b082b08u), uint2(0x08082b08u, 0x2b082b08u), uint2(0x082b1919u, 0x2b082b08u),
	uint2(0x19192b2bu, 0x2b082b08u), uint2(0x2b080808u, 0x2b082b08u), uint2(0x2b08082bu, 0x2b082b08u), uint2(0x2b2b2b08u, 0x2b082b08u),
	uint2(0x0808192bu, 0x2b082b19u), uint2(0x082b082bu, 0x2b082b2bu), uint2(0x2b080808u, 0x2b082b2bu), uint2(0x2b082b08u, 0x2b082b2bu),
	uint2(0x2b19192bu, 0x2b082b2bu), uint2(0x2b2b2b08u, 0x2b082b2bu), uint2(0x08080819u, 0x2b190808u), uint2(0x08081908u, 0x2b190808u),
	uint2(0x08190808u, 0x2b190808u), uint2(0x19080808u, 0x2b190808u), uint2(0x1919192bu, 0x2b190808u), uint2(0x2b081908u, 0x2b190808u),
	uint2(0x08080808u, 0x2b190819u), uint2(0x082b082bu, 0x2b190819u), uint2(0x192b1908u, 0x2b190819u), uint2(0x1919192bu, 0x2b19082bu),
	uint2(0x2b082b19u, 0x2b19082bu), uint2(0x08080808u, 0x2b191908u), uint2(0x08081919u, 0x2b191908u), uint2(0x19081908u, 0x2b191908u),
	uint2(0x19190808u, 0x2b191908u), uint2(0x19192b08u, 0x2b191908u), uint2(0x082b2b19u, 0x2b191919u), uint2(0x2b190808u, 0x2b191919u),
	uint2(0x2b19082bu, 0x2b191919u), uint2(0x19080819u, 0x2b19192bu), uint2(0x19190819u, 0x2b192b08u), uint2(0x2b2b192bu, 0x2b192b08u),
	uint2(0x19082b19u, 0x2b192b19u), uint2(0x08191919u, 0x2b192b2bu), uint2(0x192b0808u, 0x2b192b2bu), uint2(0x08080808u, 0x2b2b0808u),
	uint2(0x0808082bu, 0x2b2b0808u), uint2(0x08082b08u, 0x2b2b0808u), uint2(0x08082b2bu, 0x2b2b0808u), uint2(0x082b0808u, 0x2b2b0808u),
	uint2(0x082b2b2bu, 0x2b2b0808u), uint2(0x2b2b0808u, 0x2b2b0808u), uint2(0x19190819u, 0x2b2b0819u), uint2(0x19192b19u, 0x2b2b0819u),
	uint2(0x2b2b192bu, 0x2b2b0819u), uint2(0x08080808u, 0x2b2b082bu), uint2(0x0808082bu, 0x2b2b082bu), uint2(0x08082b08u, 0x2b2b082bu),
	uint2(0x082b2b2bu, 0x2b2b082bu), uint2(0x2b080808u, 0x2b2b082bu), uint2(0x2b2b0808u, 0x2b2b082bu), uint2(0x19080808u, 0x2b2b1908u),
	uint2(0x2b191919u, 0x2b2b1908u), uint2(0x192b1919u, 0x2b2b192bu), uint2(0x2b192b08u, 0x2b2b192bu), uint2(0x08082b2bu, 0x2b2b2b08u),
	uint2(0x082b0808u, 0x2b2b2b08u), uint2(0x082b082bu, 0x2b2b2b08u), uint2(0x082b2b08u, 0x2b2b2b08u), uint2(0x2b2b0808u, 0x2b2b2b08u),
	uint2(0x2b2b2b08u, 0x2b2b2b08u), uint2(0x08081908u, 0x2b2b2b19u), uint2(0x2b081908u, 0x2b2b2b19u), uint2(0x2b08192bu, 0x2b2b2b19u),
	uint2(0x082b2b08u, 0x2b2b2b2bu), uint2(0x082b2b2bu, 0x2b2b2b2bu), uint2(0x2b190819u, 0x2b2b2b2bu), uint2(0x2b2b2b2bu, 0x2b2b2b2bu),
};

constant uint2 kIq2sGrid[1024] = {
	uint2(0x08080808u, 0x08080808u), uint2(0x0808082bu, 0x08080808u), uint2(0x08081919u, 0x08080808u), uint2(0x08082b08u, 0x08080808u),
	uint2(0x08082b2bu, 0x08080808u), uint2(0x08190819u, 0x08080808u), uint2(0x08191908u, 0x08080808u), uint2(0x0819192bu, 0x08080808u),
	uint2(0x08192b19u, 0x08080808u), uint2(0x082b0808u, 0x08080808u), uint2(0x082b082bu, 0x08080808u), uint2(0x082b1919u, 0x08080808u),
	uint2(0x082b2b08u, 0x08080808u), uint2(0x19080819u, 0x08080808u), uint2(0x19081908u, 0x08080808u), uint2(0x1908192bu, 0x08080808u),
	uint2(0x19082b19u, 0x08080808u), uint2(0x19190808u, 0x08080808u), uint2(0x1919082bu, 0x08080808u), uint2(0x19191919u, 0x08080808u),
	uint2(0x19192b08u, 0x08080808u), uint2(0x192b0819u, 0x08080808u), uint2(0x192b1908u, 0x08080808u), uint2(0x192b192bu, 0x08080808u),
	uint2(0x192b2b19u, 0x08080808u), uint2(0x2b080808u, 0x08080808u), uint2(0x2b08082bu, 0x08080808u), uint2(0x2b081919u, 0x08080808u),
	uint2(0x2b082b08u, 0x08080808u), uint2(0x2b190819u, 0x08080808u), uint2(0x2b191908u, 0x08080808u), uint2(0x2b2b0808u, 0x08080808u),
	uint2(0x2b2b1919u, 0x08080808u), uint2(0x2b2b2b2bu, 0x08080808u), uint2(0x08080819u, 0x08080819u), uint2(0x08081908u, 0x08080819u),
	uint2(0x0808192bu, 0x08080819u), uint2(0x08082b19u, 0x08080819u), uint2(0x08190808u, 0x08080819u), uint2(0x0819082bu, 0x08080819u),
	uint2(0x08191919u, 0x08080819u), uint2(0x08192b08u, 0x08080819u), uint2(0x082b0819u, 0x08080819u), uint2(0x082b1908u, 0x08080819u),
	uint2(0x19080808u, 0x08080819u), uint2(0x1908082bu, 0x08080819u), uint2(0x19081919u, 0x08080819u), uint2(0x19082b08u, 0x08080819u),
	uint2(0x19190819u, 0x08080819u), uint2(0x19191908u, 0x08080819u), uint2(0x1919192bu, 0x08080819u), uint2(0x19192b19u, 0x08080819u),
	uint2(0x192b0808u, 0x08080819u), uint2(0x192b1919u, 0x08080819u), uint2(0x192b2b08u, 0x08080819u), uint2(0x2b080819u, 0x08080819u),
	uint2(0x2b081908u, 0x08080819u), uint2(0x2b190808u, 0x08080819u), uint2(0x2b19082bu, 0x08080819u), uint2(0x2b191919u, 0x08080819u),
	uint2(0x2b2b0819u, 0x08080819u), uint2(0x2b2b1908u, 0x08080819u), uint2(0x08080808u, 0x0808082bu), uint2(0x0808082bu, 0x0808082bu),
	uint2(0x08081919u, 0x0808082bu), uint2(0x08082b08u, 0x0808082bu), uint2(0x08190819u, 0x0808082bu), uint2(0x08191908u, 0x0808082bu),
	uint2(0x082b0808u, 0x0808082bu), uint2(0x082b2b2bu, 0x0808082bu), uint2(0x19080819u, 0x0808082bu), uint2(0x19081908u, 0x0808082bu),
	uint2(0x1908192bu, 0x0808082bu), uint2(0x19082b19u, 0x0808082bu), uint2(0x19190808u, 0x0808082bu), uint2(0x19191919u, 0x0808082bu),
	uint2(0x2b080808u, 0x0808082bu), uint2(0x2b081919u, 0x0808082bu), uint2(0x2b082b2bu, 0x0808082bu), uint2(0x2b191908u, 0x0808082bu),
	uint2(0x2b2b082bu, 0x0808082bu), uint2(0x08080819u, 0x08081908u), uint2(0x08081908u, 0x08081908u), uint2(0x0808192bu, 0x08081908u),
	uint2(0x08082b19u, 0x08081908u), uint2(0x08190808u, 0x08081908u), uint2(0x0819082bu, 0x08081908u), uint2(0x08191919u, 0x08081908u),
	uint2(0x08192b08u, 0x08081908u), uint2(0x082b0819u, 0x08081908u), uint2(0x082b1908u, 0x08081908u), uint2(0x082b192bu, 0x08081908u),
	uint2(0x082b2b19u, 0x08081908u), uint2(0x19080808u, 0x08081908u), uint2(0x1908082bu, 0x08081908u), uint2(0x19081919u, 0x08081908u),
	uint2(0x19082b08u, 0x08081908u), uint2(0x19082b2bu, 0x08081908u), uint2(0x19190819u, 0x08081908u), uint2(0x19191908u, 0x08081908u),
	uint2(0x1919192bu, 0x08081908u), uint2(0x19192b19u, 0x08081908u), uint2(0x192b0808u, 0x08081908u), uint2(0x192b082bu, 0x08081908u),
	uint2(0x192b1919u, 0x08081908u), uint2(0x2b080819u, 0x08081908u), uint2(0x2b081908u, 0x08081908u), uint2(0x2b08192bu, 0x08081908u),
	uint2(0x2b082b19u, 0x08081908u), uint2(0x2b190808u, 0x08081908u), uint2(0x2b191919u, 0x08081908u), uint2(0x2b192b08u, 0x08081908u),
	uint2(0x2b2b0819u, 0x08081908u), uint2(0x2b2b1908u, 0x08081908u), uint2(0x08080808u, 0x08081919u), uint2(0x0808082bu, 0x08081919u),
	uint2(0x08081919u, 0x08081919u), uint2(0x08082b08u, 0x08081919u), uint2(0x08082b2bu, 0x08081919u), uint2(0x08190819u, 0x08081919u),
	uint2(0x08191908u, 0x08081919u), uint2(0x0819192bu, 0x08081919u), uint2(0x08192b19u, 0x08081919u), uint2(0x082b0808u, 0x08081919u),
	uint2(0x082b1919u, 0x08081919u), uint2(0x082b2b08u, 0x08081919u), uint2(0x19080819u, 0x08081919u), uint2(0x19081908u, 0x08081919u),
	uint2(0x1908192bu, 0x08081919u), uint2(0x19082b19u, 0x08081919u), uint2(0x19190808u, 0x08081919u), uint2(0x1919082bu, 0x08081919u),
	uint2(0x19191919u, 0x08081919u), uint2(0x19192b08u, 0x08081919u), uint2(0x192b0819u, 0x08081919u), uint2(0x192b1908u, 0x08081919u),
	uint2(0x2b080808u, 0x08081919u), uint2(0x2b08082bu, 0x08081919u), uint2(0x2b081919u, 0x08081919u), uint2(0x2b082b08u, 0x08081919u),
	uint2(0x2b190819u, 0x08081919u), uint2(0x2b191908u, 0x08081919u), uint2(0x2b2b0808u, 0x08081919u), uint2(0x08080819u, 0x0808192bu),
	uint2(0x08081908u, 0x0808192bu), uint2(0x0808192bu, 0x0808192bu), uint2(0x08082b19u, 0x0808192bu), uint2(0x08190808u, 0x0808192bu),
	uint2(0x08191919u, 0x0808192bu), uint2(0x19080808u, 0x0808192bu), uint2(0x19081919u, 0x0808192bu), uint2(0x19082b08u, 0x0808192bu),
	uint2(0x19190819u, 0x0808192bu), uint2(0x19191908u, 0x0808192bu), uint2(0x192b0808u, 0x0808192bu), uint2(0x2b080819u, 0x0808192bu),
	uint2(0x2b081908u, 0x0808192bu), uint2(0x2b190808u, 0x0808192bu), uint2(0x08080808u, 0x08082b08u), uint2(0x0808082bu, 0x08082b08u),
	uint2(0x08081919u, 0x08082b08u), uint2(0x08082b08u, 0x08082b08u), uint2(0x08190819u, 0x08082b08u), uint2(0x08191908u, 0x08082b08u),
	uint2(0x0819192bu, 0x08082b08u), uint2(0x08192b19u, 0x08082b08u), uint2(0x082b0808u, 0x08082b08u), uint2(0x082b1919u, 0x08082b08u),
	uint2(0x082b2b2bu, 0x08082b08u), uint2(0x19080819u, 0x08082b08u), uint2(0x19081908u, 0x08082b08u), uint2(0x1908192bu, 0x08082b08u),
	uint2(0x19082b19u, 0x08082b08u), uint2(0x19190808u, 0x08082b08u), uint2(0x1919082bu, 0x08082b08u), uint2(0x19191919u, 0x08082b08u),
	uint2(0x19192b08u, 0x08082b08u), uint2(0x192b0819u, 0x08082b08u), uint2(0x192b1908u, 0x08082b08u), uint2(0x2b080808u, 0x08082b08u),
	uint2(0x2b081919u, 0x08082b08u), uint2(0x2b191908u, 0x08082b08u), uint2(0x2b2b2b2bu, 0x08082b08u), uint2(0x08080819u, 0x08082b19u),
	uint2(0x08081908u, 0x08082b19u), uint2(0x08190808u, 0x08082b19u), uint2(0x0819082bu, 0x08082b19u), uint2(0x08191919u, 0x08082b19u),
	uint2(0x08192b08u, 0x08082b19u), uint2(0x082b0819u, 0x08082b19u), uint2(0x19080808u, 0x08082b19u), uint2(0x19081919u, 0x08082b19u),
	uint2(0x19082b08u, 0x08082b19u), uint2(0x19190819u, 0x08082b19u), uint2(0x19191908u, 0x08082b19u), uint2(0x192b0808u, 0x08082b19u),
	uint2(0x2b080819u, 0x08082b19u), uint2(0x2b190808u, 0x08082b19u), uint2(0x08080808u, 0x08082b2bu), uint2(0x08190819u, 0x08082b2bu),
	uint2(0x08191908u, 0x08082b2bu), uint2(0x082b082bu, 0x08082b2bu), uint2(0x082b2b08u, 0x08082b2bu), uint2(0x082b2b2bu, 0x08082b2bu),
	uint2(0x19190808u, 0x08082b2bu), uint2(0x2b192b19u, 0x08082b2bu), uint2(0x08080819u, 0x08190808u), uint2(0x08081908u, 0x08190808u),
	uint2(0x0808192bu, 0x08190808u), uint2(0x08082b19u, 0x08190808u), uint2(0x08190808u, 0x08190808u), uint2(0x0819082bu, 0x08190808u),
	uint2(0x08191919u, 0x08190808u), uint2(0x08192b08u, 0x08190808u), uint2(0x082b0819u, 0x08190808u), uint2(0x082b1908u, 0x08190808u),
	uint2(0x082b192bu, 0x08190808u), uint2(0x19080808u, 0x08190808u), uint2(0x1908082bu, 0x08190808u), uint2(0x19081919u, 0x08190808u),
	uint2(0x19082b08u, 0x08190808u), uint2(0x19190819u, 0x08190808u), uint2(0x19191908u, 0x08190808u), uint2(0x1919192bu, 0x08190808u),
	uint2(0x19192b19u, 0x08190808u), uint2(0x192b0808u, 0x08190808u), uint2(0x192b082bu, 0x08190808u), uint2(0x192b1919u, 0x08190808u),
	uint2(0x192b2b08u, 0x08190808u), uint2(0x2b080819u, 0x08190808u), uint2(0x2b081908u, 0x08190808u), uint2(0x2b08192bu, 0x08190808u),
	uint2(0x2b190808u, 0x08190808u), uint2(0x2b191919u, 0x08190808u), uint2(0x2b192b08u, 0x08190808u), uint2(0x2b2b0819u, 0x08190808u),
	uint2(0x2b2b1908u, 0x08190808u), uint2(0x08080808u, 0x08190819u), uint2(0x0808082bu, 0x08190819u), uint2(0x08081919u, 0x08190819u),
	uint2(0x08082b08u, 0x08190819u), uint2(0x08082b2bu, 0x08190819u), uint2(0x08190819u, 0x08190819u), uint2(0x08191908u, 0x08190819u),
	uint2(0x0819192bu, 0x08190819u), uint2(0x08192b19u, 0x08190819u), uint2(0x082b0808u, 0x08190819u), uint2(0x082b082bu, 0x08190819u),
	uint2(0x082b1919u, 0x08190819u), uint2(0x082b2b08u, 0x08190819u), uint2(0x19080819u, 0x08190819u), uint2(0x19081908u, 0x08190819u),
	uint2(0x1908192bu, 0x08190819u), uint2(0x19082b19u, 0x08190819u), uint2(0x19190808u, 0x08190819u), uint2(0x1919082bu, 0x08190819u),
	uint2(0x19191919u, 0x08190819u), uint2(0x19192b08u, 0x08190819u), uint2(0x192b0819u, 0x08190819u), uint2(0x192b1908u, 0x08190819u),
	uint2(0x2b080808u, 0x08190819u), uint2(0x2b08082bu, 0x08190819u), uint2(0x2b081919u, 0x08190819u), uint2(0x2b082b08u, 0x08190819u),
	uint2(0x2b190819u, 0x08190819u), uint2(0x2b191908u, 0x08190819u), uint2(0x08080819u, 0x0819082bu), uint2(0x08081908u, 0x0819082bu),
	uint2(0x08082b19u, 0x0819082bu), uint2(0x08190808u, 0x0819082bu), uint2(0x08191919u, 0x0819082bu), uint2(0x082b0819u, 0x0819082bu),
	uint2(0x082b1908u, 0x0819082bu), uint2(0x19080808u, 0x0819082bu), uint2(0x19081919u, 0x0819082bu), uint2(0x19190819u, 0x0819082bu),
	uint2(0x19191908u, 0x0819082bu), uint2(0x2b080819u, 0x0819082bu), uint2(0x2b081908u, 0x0819082bu), uint2(0x2b190808u, 0x0819082bu),
	uint2(0x08080808u, 0x08191908u), uint2(0x0808082bu, 0x08191908u), uint2(0x08081919u, 0x08191908u), uint2(0x08082b08u, 0x08191908u),
	uint2(0x08190819u, 0x08191908u), uint2(0x08191908u, 0x08191908u), uint2(0x0819192bu, 0x08191908u), uint2(0x08192b19u, 0x08191908u),
	uint2(0x082b0808u, 0x08191908u), uint2(0x082b1919u, 0x08191908u), uint2(0x082b2b08u, 0x08191908u), uint2(0x19080819u, 0x08191908u),
	uint2(0x19081908u, 0x08191908u), uint2(0x1908192bu, 0x08191908u), uint2(0x19082b19u, 0x08191908u), uint2(0x19190808u, 0x08191908u),
	uint2(0x1919082bu, 0x08191908u), uint2(0x19191919u, 0x08191908u), uint2(0x19192b08u, 0x08191908u), uint2(0x192b0819u, 0x08191908u),
	uint2(0x192b1908u, 0x08191908u), uint2(0x2b080808u, 0x08191908u), uint2(0x2b08082bu, 0x08191908u), uint2(0x2b081919u, 0x08191908u),
	uint2(0x2b082b08u, 0x08191908u), uint2(0x2b190819u, 0x08191908u), uint2(0x2b191908u, 0x08191908u), uint2(0x2b2b0808u, 0x08191908u),
	uint2(0x08080819u, 0x08191919u), uint2(0x08081908u, 0x08191919u), uint2(0x0808192bu, 0x08191919u), uint2(0x08082b19u, 0x08191919u),
	uint2(0x08190808u, 0x08191919u), uint2(0x0819082bu, 0x08191919u), uint2(0x08191919u, 0x08191919u), uint2(0x08192b08u, 0x08191919u),
	uint2(0x082b0819u, 0x08191919u), uint2(0x082b1908u, 0x08191919u), uint2(0x19080808u, 0x08191919u), uint2(0x1908082bu, 0x08191919u),
	uint2(0x19081919u, 0x08191919u), uint2(0x19082b08u, 0x08191919u), uint2(0x19190819u, 0x08191919u), uint2(0x19191908u, 0x08191919u),
	uint2(0x192b0808u, 0x08191919u), uint2(0x2b080819u, 0x08191919u), uint2(0x2b081908u, 0x08191919u), uint2(0x2b190808u, 0x08191919u),
	uint2(0x08080808u, 0x0819192bu), uint2(0x08081919u, 0x0819192bu), uint2(0x08082b08u, 0x0819192bu), uint2(0x08190819u, 0x0819192bu),
	uint2(0x08191908u, 0x0819192bu), uint2(0x082b0808u, 0x0819192bu), uint2(0x19080819u, 0x0819192bu), uint2(0x19081908u, 0x0819192bu),
	uint2(0x19190808u, 0x0819192bu), uint2(0x2b080808u, 0x0819192bu), uint2(0x2b2b2b2bu, 0x0819192bu), uint2(0x08080819u, 0x08192b08u),
	uint2(0x08081908u, 0x08192b08u), uint2(0x0808192bu, 0x08192b08u), uint2(0x08082b19u, 0x08192b08u), uint2(0x08190808u, 0x08192b08u),
	uint2(0x08191919u, 0x08192b08u), uint2(0x08192b08u, 0x08192b08u), uint2(0x082b0819u, 0x08192b08u), uint2(0x19080808u, 0x08192b08u),
	uint2(0x1908082bu, 0x08192b08u), uint2(0x19081919u, 0x08192b08u), uint2(0x19082b08u, 0x08192b08u), uint2(0x19190819u, 0x08192b08u),
	uint2(0x19191908u, 0x08192b08u), uint2(0x192b0808u, 0x08192b08u), uint2(0x2b080819u, 0x08192b08u), uint2(0x2b081908u, 0x08192b08u),
	uint2(0x08080808u, 0x08192b19u), uint2(0x0808082bu, 0x08192b19u), uint2(0x08081919u, 0x08192b19u), uint2(0x08082b08u, 0x08192b19u),
	uint2(0x08190819u, 0x08192b19u), uint2(0x08191908u, 0x08192b19u), uint2(0x082b0808u, 0x08192b19u), uint2(0x19080819u, 0x08192b19u),
	uint2(0x19081908u, 0x08192b19u), uint2(0x19190808u, 0x08192b19u), uint2(0x192b2b19u, 0x08192b19u), uint2(0x2b2b082bu, 0x08192b19u),
	uint2(0x08081908u, 0x08192b2bu), uint2(0x08190808u, 0x08192b2bu), uint2(0x19080808u, 0x08192b2bu), uint2(0x1919192bu, 0x08192b2bu),
	uint2(0x08080808u, 0x082b0808u), uint2(0x0808082bu, 0x082b0808u), uint2(0x08081919u, 0x082b0808u), uint2(0x08082b08u, 0x082b0808u),
	uint2(0x08190819u, 0x082b0808u), uint2(0x08191908u, 0x082b0808u), uint2(0x0819192bu, 0x082b0808u), uint2(0x08192b19u, 0x082b0808u),
	uint2(0x082b0808u, 0x082b0808u), uint2(0x082b1919u, 0x082b0808u), uint2(0x082b2b2bu, 0x082b0808u), uint2(0x19080819u, 0x082b0808u),
	uint2(0x19081908u, 0x082b0808u), uint2(0x19190808u, 0x082b0808u), uint2(0x1919082bu, 0x082b0808u), uint2(0x19191919u, 0x082b0808u),
	uint2(0x192b1908u, 0x082b0808u), uint2(0x2b080808u, 0x082b0808u), uint2(0x2b082b2bu, 0x082b0808u), uint2(0x2b191908u, 0x082b0808u),
	uint2(0x2b2b2b2bu, 0x082b0808u), uint2(0x08080819u, 0x082b0819u), uint2(0x08081908u, 0x082b0819u), uint2(0x08190808u, 0x082b0819u),
	uint2(0x0819082bu, 0x082b0819u), uint2(0x08191919u, 0x082b0819u), uint2(0x082b0819u, 0x082b0819u), uint2(0x19080808u, 0x082b0819u),
	uint2(0x1908082bu, 0x082b0819u), uint2(0x19081919u, 0x082b0819u), uint2(0x19190819u, 0x082b0819u), uint2(0x19191908u, 0x082b0819u),
	uint2(0x192b0808u, 0x082b0819u), uint2(0x2b080819u, 0x082b0819u), uint2(0x2b081908u, 0x082b0819u), uint2(0x2b190808u, 0x082b0819u),
	uint2(0x08080808u, 0x082b082bu), uint2(0x08082b2bu, 0x082b082bu), uint2(0x082b082bu, 0x082b082bu), uint2(0x082b2b08u, 0x082b082bu),
	uint2(0x082b2b2bu, 0x082b082bu), uint2(0x19081908u, 0x082b082bu), uint2(0x19190808u, 0x082b082bu), uint2(0x2b082b08u, 0x082b082bu),
	uint2(0x2b082b2bu, 0x082b082bu), uint2(0x2b2b2b08u, 0x082b082bu), uint2(0x08080819u, 0x082b1908u), uint2(0x08081908u, 0x082b1908u),
	uint2(0x0808192bu, 0x082b1908u), uint2(0x08082b19u, 0x082b1908u), uint2(0x08190808u, 0x082b1908u), uint2(0x08191919u, 0x082b1908u),
	uint2(0x08192b08u, 0x082b1908u), uint2(0x082b0819u, 0x082b1908u), uint2(0x082b1908u, 0x082b1908u), uint2(0x19080808u, 0x082b1908u),
	uint2(0x1908082bu, 0x082b1908u), uint2(0x19081919u, 0x082b1908u), uint2(0x19082b08u, 0x082b1908u), uint2(0x19190819u, 0x082b1908u),
	uint2(0x19191908u, 0x082b1908u), uint2(0x192b0808u, 0x082b1908u), uint2(0x2b080819u, 0x082b1908u), uint2(0x2b081908u, 0x082b1908u),
	uint2(0x2b190808u, 0x082b1908u), uint2(0x08080808u, 0x082b1919u), uint2(0x08081919u, 0x082b1919u), uint2(0x08082b08u, 0x082b1919u),
	uint2(0x08190819u, 0x082b1919u), uint2(0x08191908u, 0x082b1919u), uint2(0x082b0808u, 0x082b1919u), uint2(0x19080819u, 0x082b1919u),
	uint2(0x19081908u, 0x082b1919u), uint2(0x19190808u, 0x082b1919u), uint2(0x192b192bu, 0x082b1919u), uint2(0x2b080808u, 0x082b1919u),
	uint2(0x08080819u, 0x082b192bu), uint2(0x08081908u, 0x082b192bu), uint2(0x08190808u, 0x082b192bu), uint2(0x19080808u, 0x082b192bu),
	uint2(0x19192b19u, 0x082b192bu), uint2(0x08080808u, 0x082b2b08u), uint2(0x08081919u, 0x082b2b08u), uint2(0x08190819u, 0x082b2b08u),
	uint2(0x08191908u, 0x082b2b08u), uint2(0x19080819u, 0x082b2b08u), uint2(0x19081908u, 0x082b2b08u), uint2(0x19190808u, 0x082b2b08u),
	uint2(0x2b082b2bu, 0x082b2b08u), uint2(0x2b2b2b2bu, 0x082b2b08u), uint2(0x08080819u, 0x082b2b19u), uint2(0x08081908u, 0x082b2b19u),
	uint2(0x08190808u, 0x082b2b19u), uint2(0x2b191919u, 0x082b2b19u), uint2(0x08082b2bu, 0x082b2b2bu), uint2(0x082b082bu, 0x082b2b2bu),
	uint2(0x192b1908u, 0x082b2b2bu), uint2(0x2b082b08u, 0x082b2b2bu), uint2(0x2b082b2bu, 0x082b2b2bu), uint2(0x08080819u, 0x19080808u),
	uint2(0x08081908u, 0x19080808u), uint2(0x0808192bu, 0x19080808u), uint2(0x08082b19u, 0x19080808u), uint2(0x08190808u, 0x19080808u),
	uint2(0x0819082bu, 0x19080808u), uint2(0x08191919u, 0x19080808u), uint2(0x08192b08u, 0x19080808u), uint2(0x08192b2bu, 0x19080808u),
	uint2(0x082b0819u, 0x19080808u), uint2(0x082b1908u, 0x19080808u), uint2(0x082b192bu, 0x19080808u), uint2(0x19080808u, 0x19080808u),
	uint2(0x1908082bu, 0x19080808u), uint2(0x19081919u, 0x19080808u), uint2(0x19082b08u, 0x19080808u), uint2(0x19082b2bu, 0x19080808u),
	uint2(0x19190819u, 0x19080808u), uint2(0x19191908u, 0x19080808u), uint2(0x1919192bu, 0x19080808u), uint2(0x19192b19u, 0x19080808u),
	uint2(0x192b0808u, 0x19080808u), uint2(0x192b082bu, 0x19080808u), uint2(0x192b1919u, 0x19080808u), uint2(0x2b080819u, 0x19080808u),
	uint2(0x2b081908u, 0x19080808u), uint2(0x2b190808u, 0x19080808u), uint2(0x2b191919u, 0x19080808u), uint2(0x2b192b08u, 0x19080808u),
	uint2(0x2b2b0819u, 0x19080808u), uint2(0x2b2b1908u, 0x19080808u), uint2(0x08080808u, 0x19080819u), uint2(0x0808082bu, 0x19080819u),
	uint2(0x08081919u, 0x19080819u), uint2(0x08082b08u, 0x19080819u), uint2(0x08190819u, 0x19080819u), uint2(0x08191908u, 0x19080819u),
	uint2(0x0819192bu, 0x19080819u), uint2(0x08192b19u, 0x19080819u), uint2(0x082b0808u, 0x19080819u), uint2(0x082b082bu, 0x19080819u),
	uint2(0x082b1919u, 0x19080819u), uint2(0x19080819u, 0x19080819u), uint2(0x19081908u, 0x19080819u), uint2(0x1908192bu, 0x19080819u),
	uint2(0x19082b19u, 0x19080819u), uint2(0x19190808u, 0x19080819u), uint2(0x1919082bu, 0x19080819u), uint2(0x19191919u, 0x19080819u),
	uint2(0x19192b08u, 0x19080819u), uint2(0x192b0819u, 0x19080819u), uint2(0x192b1908u, 0x19080819u), uint2(0x2b080808u, 0x19080819u),
	uint2(0x2b08082bu, 0x19080819u), uint2(0x2b081919u, 0x19080819u), uint2(0x2b082b08u, 0x19080819u), uint2(0x2b190819u, 0x19080819u),
	uint2(0x2b191908u, 0x19080819u), uint2(0x2b2b0808u, 0x19080819u), uint2(0x08080819u, 0x1908082bu), uint2(0x08081908u, 0x1908082bu),
	uint2(0x08190808u, 0x1908082bu), uint2(0x0819082bu, 0x1908082bu), uint2(0x08191919u, 0x1908082bu), uint2(0x08192b08u, 0x1908082bu),
	uint2(0x082b1908u, 0x1908082bu), uint2(0x19080808u, 0x1908082bu), uint2(0x19081919u, 0x1908082bu), uint2(0x19082b08u, 0x1908082bu),
	uint2(0x19190819u, 0x1908082bu), uint2(0x19191908u, 0x1908082bu), uint2(0x192b0808u, 0x1908082bu), uint2(0x2b080819u, 0x1908082bu),
	uint2(0x2b081908u, 0x1908082bu), uint2(0x08080808u, 0x19081908u), uint2(0x0808082bu, 0x19081908u), uint2(0x08081919u, 0x19081908u),
	uint2(0x08082b08u, 0x19081908u), uint2(0x08082b2bu, 0x19081908u), uint2(0x08190819u, 0x19081908u), uint2(0x08191908u, 0x19081908u),
	uint2(0x0819192bu, 0x19081908u), uint2(0x08192b19u, 0x19081908u), uint2(0x082b0808u, 0x19081908u), uint2(0x082b082bu, 0x19081908u),
	uint2(0x082b1919u, 0x19081908u), uint2(0x082b2b08u, 0x19081908u), uint2(0x19080819u, 0x19081908u), uint2(0x19081908u, 0x19081908u),
	uint2(0x1908192bu, 0x19081908u), uint2(0x19082b19u, 0x19081908u), uint2(0x19190808u, 0x19081908u), uint2(0x1919082bu, 0x19081908u),
	uint2(0x19191919u, 0x19081908u), uint2(0x19192b08u, 0x19081908u), uint2(0x192b0819u, 0x19081908u), uint2(0x192b1908u, 0x19081908u),
	uint2(0x2b080808u, 0x19081908u), uint2(0x2b08082bu, 0x19081908u), uint2(0x2b081919u, 0x19081908u), uint2(0x2b082b08u, 0x19081908u),
	uint2(0x2b190819u, 0x19081908u), uint2(0x2b191908u, 0x19081908u), uint2(0x2b2b0808u, 0x19081908u), uint2(0x08080819u, 0x19081919u),
	uint2(0x08081908u, 0x19081919u), uint2(0x0808192bu, 0x19081919u), uint2(0x08082b19u, 0x19081919u), uint2(0x08190808u, 0x19081919u),
	uint2(0x0819082bu, 0x19081919u), uint2(0x08191919u, 0x19081919u), uint2(0x08192b08u, 0x19081919u), uint2(0x082b0819u, 0x19081919u),
	uint2(0x082b1908u, 0x19081919u), uint2(0x19080808u, 0x19081919u), uint2(0x1908082bu, 0x19081919u), uint2(0x19081919u, 0x19081919u),
	uint2(0x19082b08u, 0x19081919u), uint2(0x19190819u, 0x19081919u), uint2(0x19191908u, 0x19081919u), uint2(0x192b0808u, 0x19081919u),
	uint2(0x192b2b2bu, 0x19081919u), uint2(0x2b080819u, 0x19081919u), uint2(0x2b081908u, 0x19081919u), uint2(0x2b190808u, 0x19081919u),
	uint2(0x08080808u, 0x1908192bu), uint2(0x0808082bu, 0x1908192bu), uint2(0x08081919u, 0x1908192bu), uint2(0x08082b08u, 0x1908192bu),
	uint2(0x08190819u, 0x1908192bu), uint2(0x08191908u, 0x1908192bu), uint2(0x082b0808u, 0x1908192bu), uint2(0x19080819u, 0x1908192bu),
	uint2(0x19081908u, 0x1908192bu), uint2(0x19190808u, 0x1908192bu), uint2(0x2b080808u, 0x1908192bu), uint2(0x2b2b1919u, 0x1908192bu),
	uint2(0x08080819u, 0x19082b08u), uint2(0x08081908u, 0x19082b08u), uint2(0x08082b19u, 0x19082b08u), uint2(0x08190808u, 0x19082b08u),
	uint2(0x0819082bu, 0x19082b08u), uint2(0x08191919u, 0x19082b08u), uint2(0x08192b08u, 0x19082b08u), uint2(0x082b0819u, 0x19082b08u),
	uint2(0x082b1908u, 0x19082b08u), uint2(0x19080808u, 0x19082b08u), uint2(0x1908082bu, 0x19082b08u), uint2(0x19081919u, 0x19082b08u),
	uint2(0x19082b08u, 0x19082b08u), uint2(0x19190819u, 0x19082b08u), uint2(0x19191908u, 0x19082b08u), uint2(0x192b0808u, 0x19082b08u),
	uint2(0x2b081908u, 0x19082b08u), uint2(0x2b190808u, 0x19082b08u), uint2(0x08080808u, 0x19082b19u), uint2(0x0808082bu, 0x19082b19u),
	uint2(0x08081919u, 0x19082b19u), uint2(0x08082b08u, 0x19082b19u), uint2(0x08190819u, 0x19082b19u), uint2(0x08191908u, 0x19082b19u),
	uint2(0x082b0808u, 0x19082b19u), uint2(0x19080819u, 0x19082b19u), uint2(0x19081908u, 0x19082b19u), uint2(0x19190808u, 0x19082b19u),
	uint2(0x2b080808u, 0x19082b19u), uint2(0x2b19192bu, 0x19082b19u), uint2(0x08080819u, 0x19082b2bu), uint2(0x08081908u, 0x19082b2bu),
	uint2(0x08190808u, 0x19082b2bu), uint2(0x19080808u, 0x19082b2bu), uint2(0x08080808u, 0x19190808u), uint2(0x0808082bu, 0x19190808u),
	uint2(0x08081919u, 0x19190808u), uint2(0x08082b08u, 0x19190808u), uint2(0x08190819u, 0x19190808u), uint2(0x08191908u, 0x19190808u),
	uint2(0x0819192bu, 0x19190808u), uint2(0x08192b19u, 0x19190808u), uint2(0x082b0808u, 0x19190808u), uint2(0x082b082bu, 0x19190808u),
	uint2(0x082b1919u, 0x19190808u), uint2(0x082b2b08u, 0x19190808u), uint2(0x19080819u, 0x19190808u), uint2(0x19081908u, 0x19190808u),
	uint2(0x1908192bu, 0x19190808u), uint2(0x19082b19u, 0x19190808u), uint2(0x19190808u, 0x19190808u), uint2(0x1919082bu, 0x19190808u),
	uint2(0x19191919u, 0x19190808u), uint2(0x19192b08u, 0x19190808u), uint2(0x192b0819u, 0x19190808u), uint2(0x192b1908u, 0x19190808u),
	uint2(0x2b080808u, 0x19190808u), uint2(0x2b08082bu, 0x19190808u), uint2(0x2b081919u, 0x19190808u), uint2(0x2b082b08u, 0x19190808u),
	uint2(0x2b190819u, 0x19190808u), uint2(0x2b191908u, 0x19190808u), uint2(0x08080819u, 0x19190819u), uint2(0x08081908u, 0x19190819u),
	uint2(0x0808192bu, 0x19190819u), uint2(0x08082b19u, 0x19190819u), uint2(0x08190808u, 0x19190819u), uint2(0x0819082bu, 0x19190819u),
	uint2(0x08191919u, 0x19190819u), uint2(0x08192b08u, 0x19190819u), uint2(0x082b0819u, 0x19190819u), uint2(0x082b1908u, 0x19190819u),
	uint2(0x19080808u, 0x19190819u), uint2(0x1908082bu, 0x19190819u), uint2(0x19081919u, 0x19190819u), uint2(0x19082b08u, 0x19190819u),
	uint2(0x19190819u, 0x19190819u), uint2(0x19191908u, 0x19190819u), uint2(0x192b0808u, 0x19190819u), uint2(0x2b080819u, 0x19190819u),
	uint2(0x2b081908u, 0x19190819u), uint2(0x2b190808u, 0x19190819u), uint2(0x08080808u, 0x1919082bu), uint2(0x08081919u, 0x1919082bu),
	uint2(0x08082b08u, 0x1919082bu), uint2(0x08190819u, 0x1919082bu), uint2(0x08191908u, 0x1919082bu), uint2(0x082b0808u, 0x1919082bu),
	uint2(0x19080819u, 0x1919082bu), uint2(0x19081908u, 0x1919082bu), uint2(0x19190808u, 0x1919082bu), uint2(0x192b2b19u, 0x1919082bu),
	uint2(0x2b080808u, 0x1919082bu), uint2(0x08080819u, 0x19191908u), uint2(0x08081908u, 0x19191908u), uint2(0x0808192bu, 0x19191908u),
	uint2(0x08082b19u, 0x19191908u), uint2(0x08190808u, 0x19191908u), uint2(0x0819082bu, 0x19191908u), uint2(0x08191919u, 0x19191908u),
	uint2(0x08192b08u, 0x19191908u), uint2(0x082b0819u, 0x19191908u), uint2(0x082b1908u, 0x19191908u), uint2(0x19080808u, 0x19191908u),
	uint2(0x1908082bu, 0x19191908u), uint2(0x19081919u, 0x19191908u), uint2(0x19082b08u, 0x19191908u), uint2(0x19190819u, 0x19191908u),
	uint2(0x19191908u, 0x19191908u), uint2(0x192b0808u, 0x19191908u), uint2(0x2b080819u, 0x19191908u), uint2(0x2b081908u, 0x19191908u),
	uint2(0x2b190808u, 0x19191908u), uint2(0x08080808u, 0x19191919u), uint2(0x0808082bu, 0x19191919u), uint2(0x08081919u, 0x19191919u),
	uint2(0x08082b08u, 0x19191919u), uint2(0x08190819u, 0x19191919u), uint2(0x08191908u, 0x19191919u), uint2(0x082b0808u, 0x19191919u),
	uint2(0x19080819u, 0x19191919u), uint2(0x19081908u, 0x19191919u), uint2(0x19190808u, 0x19191919u), uint2(0x2b080808u, 0x19191919u),
	uint2(0x08080819u, 0x1919192bu), uint2(0x08081908u, 0x1919192bu), uint2(0x08190808u, 0x1919192bu), uint2(0x082b192bu, 0x1919192bu),
	uint2(0x19080808u, 0x1919192bu), uint2(0x08080808u, 0x19192b08u), uint2(0x0808082bu, 0x19192b08u), uint2(0x08081919u, 0x19192b08u),
	uint2(0x08082b08u, 0x19192b08u), uint2(0x08190819u, 0x19192b08u), uint2(0x08191908u, 0x19192b08u), uint2(0x082b0808u, 0x19192b08u),
	uint2(0x19080819u, 0x19192b08u), uint2(0x19081908u, 0x19192b08u), uint2(0x19190808u, 0x19192b08u), uint2(0x19192b2bu, 0x19192b08u),
	uint2(0x2b080808u, 0x19192b08u), uint2(0x08080819u, 0x19192b19u), uint2(0x08081908u, 0x19192b19u), uint2(0x08190808u, 0x19192b19u),
	uint2(0x19080808u, 0x19192b19u), uint2(0x08080808u, 0x19192b2bu), uint2(0x08192b19u, 0x19192b2bu), uint2(0x2b081919u, 0x19192b2bu),
	uint2(0x2b2b2b08u, 0x19192b2bu), uint2(0x08080819u, 0x192b0808u), uint2(0x08081908u, 0x192b0808u), uint2(0x0808192bu, 0x192b0808u),
	uint2(0x08190808u, 0x192b0808u), uint2(0x0819082bu, 0x192b0808u), uint2(0x08191919u, 0x192b0808u), uint2(0x08192b08u, 0x192b0808u),
	uint2(0x082b0819u, 0x192b0808u), uint2(0x082b1908u, 0x192b0808u), uint2(0x19080808u, 0x192b0808u), uint2(0x19081919u, 0x192b0808u),
	uint2(0x19082b08u, 0x192b0808u), uint2(0x19190819u, 0x192b0808u), uint2(0x19191908u, 0x192b0808u), uint2(0x192b0808u, 0x192b0808u),
	uint2(0x2b081908u, 0x192b0808u), uint2(0x2b190808u, 0x192b0808u), uint2(0x08080808u, 0x192b0819u), uint2(0x0808082bu, 0x192b0819u),
	uint2(0x08081919u, 0x192b0819u), uint2(0x08082b08u, 0x192b0819u), uint2(0x08190819u, 0x192b0819u), uint2(0x08191908u, 0x192b0819u),
	uint2(0x082b0808u, 0x192b0819u), uint2(0x19080819u, 0x192b0819u), uint2(0x19081908u, 0x192b0819u), uint2(0x19190808u, 0x192b0819u),
	uint2(0x2b080808u, 0x192b0819u), uint2(0x2b192b19u, 0x192b0819u), uint2(0x08081908u, 0x192b082bu), uint2(0x08190808u, 0x192b082bu),
	uint2(0x19080808u, 0x192b082bu), uint2(0x1919192bu, 0x192b082bu), uint2(0x2b2b0819u, 0x192b082bu), uint2(0x08080808u, 0x192b1908u),
	uint2(0x08081919u, 0x192b1908u), uint2(0x08082b08u, 0x192b1908u), uint2(0x08190819u, 0x192b1908u), uint2(0x08191908u, 0x192b1908u),
	uint2(0x082b0808u, 0x192b1908u), uint2(0x19080819u, 0x192b1908u), uint2(0x19081908u, 0x192b1908u), uint2(0x19190808u, 0x192b1908u),
	uint2(0x2b080808u, 0x192b1908u), uint2(0x08080819u, 0x192b1919u), uint2(0x08081908u, 0x192b1919u), uint2(0x08190808u, 0x192b1919u),
	uint2(0x19080808u, 0x192b1919u), uint2(0x19082b2bu, 0x192b1919u), uint2(0x192b2b08u, 0x192b1919u), uint2(0x2b19082bu, 0x192b1919u),
	uint2(0x08080808u, 0x192b192bu), uint2(0x2b191908u, 0x192b192bu), uint2(0x08080819u, 0x192b2b08u), uint2(0x08081908u, 0x192b2b08u),
	uint2(0x08190808u, 0x192b2b08u), uint2(0x192b1919u, 0x192b2b08u), uint2(0x2b192b08u, 0x192b2b08u), uint2(0x08080808u, 0x192b2b19u),
	uint2(0x082b2b2bu, 0x192b2b19u), uint2(0x1908082bu, 0x192b2b2bu), uint2(0x2b2b0819u, 0x192b2b2bu), uint2(0x08080808u, 0x2b080808u),
	uint2(0x0808082bu, 0x2b080808u), uint2(0x08081919u, 0x2b080808u), uint2(0x08082b08u, 0x2b080808u), uint2(0x08190819u, 0x2b080808u),
	uint2(0x08191908u, 0x2b080808u), uint2(0x08192b19u, 0x2b080808u), uint2(0x082b0808u, 0x2b080808u), uint2(0x082b1919u, 0x2b080808u),
	uint2(0x19080819u, 0x2b080808u), uint2(0x19081908u, 0x2b080808u), uint2(0x19190808u, 0x2b080808u), uint2(0x1919082bu, 0x2b080808u),
	uint2(0x19191919u, 0x2b080808u), uint2(0x19192b08u, 0x2b080808u), uint2(0x192b0819u, 0x2b080808u), uint2(0x2b080808u, 0x2b080808u),
	uint2(0x2b081919u, 0x2b080808u), uint2(0x2b190819u, 0x2b080808u), uint2(0x2b191908u, 0x2b080808u), uint2(0x08080819u, 0x2b080819u),
	uint2(0x08081908u, 0x2b080819u), uint2(0x08082b19u, 0x2b080819u), uint2(0x08190808u, 0x2b080819u), uint2(0x0819082bu, 0x2b080819u),
	uint2(0x08191919u, 0x2b080819u), uint2(0x08192b08u, 0x2b080819u), uint2(0x082b0819u, 0x2b080819u), uint2(0x082b1908u, 0x2b080819u),
	uint2(0x19080808u, 0x2b080819u), uint2(0x1908082bu, 0x2b080819u), uint2(0x19081919u, 0x2b080819u), uint2(0x19082b08u, 0x2b080819u),
	uint2(0x19190819u, 0x2b080819u), uint2(0x19191908u, 0x2b080819u), uint2(0x2b080819u, 0x2b080819u), uint2(0x2b081908u, 0x2b080819u),
	uint2(0x2b190808u, 0x2b080819u), uint2(0x2b2b2b19u, 0x2b080819u), uint2(0x08080808u, 0x2b08082bu), uint2(0x08081919u, 0x2b08082bu),
	uint2(0x08082b2bu, 0x2b08082bu), uint2(0x08190819u, 0x2b08082bu), uint2(0x08191908u, 0x2b08082bu), uint2(0x19080819u, 0x2b08082bu),
	uint2(0x19081908u, 0x2b08082bu), uint2(0x19190808u, 0x2b08082bu), uint2(0x08080819u, 0x2b081908u), uint2(0x08081908u, 0x2b081908u),
	uint2(0x0808192bu, 0x2b081908u), uint2(0x08082b19u, 0x2b081908u), uint2(0x08190808u, 0x2b081908u), uint2(0x0819082bu, 0x2b081908u),
	uint2(0x08191919u, 0x2b081908u), uint2(0x08192b08u, 0x2b081908u), uint2(0x082b0819u, 0x2b081908u), uint2(0x19080808u, 0x2b081908u),
	uint2(0x1908082bu, 0x2b081908u), uint2(0x19081919u, 0x2b081908u), uint2(0x19082b08u, 0x2b081908u), uint2(0x19190819u, 0x2b081908u),
	uint2(0x19191908u, 0x2b081908u), uint2(0x192b0808u, 0x2b081908u), uint2(0x2b080819u, 0x2b081908u), uint2(0x2b081908u, 0x2b081908u),
	uint2(0x2b190808u, 0x2b081908u), uint2(0x08080808u, 0x2b081919u), uint2(0x0808082bu, 0x2b081919u), uint2(0x08081919u, 0x2b081919u),
	uint2(0x08082b08u, 0x2b081919u), uint2(0x08190819u, 0x2b081919u), uint2(0x08191908u, 0x2b081919u), uint2(0x082b0808u, 0x2b081919u),
	uint2(0x19080819u, 0x2b081919u), uint2(0x19081908u, 0x2b081919u), uint2(0x19190808u, 0x2b081919u), uint2(0x2b080808u, 0x2b081919u),
	uint2(0x2b082b2bu, 0x2b081919u), uint2(0x08080819u, 0x2b08192bu), uint2(0x08081908u, 0x2b08192bu), uint2(0x08190808u, 0x2b08192bu),
	uint2(0x082b2b19u, 0x2b08192bu), uint2(0x19080808u, 0x2b08192bu), uint2(0x08080808u, 0x2b082b08u), uint2(0x08081919u, 0x2b082b08u),
	uint2(0x08190819u, 0x2b082b08u), uint2(0x08191908u, 0x2b082b08u), uint2(0x19080819u, 0x2b082b08u), uint2(0x19081908u, 0x2b082b08u),
	uint2(0x19190808u, 0x2b082b08u), uint2(0x2b2b082bu, 0x2b082b08u), uint2(0x08080819u, 0x2b082b19u), uint2(0x08081908u, 0x2b082b19u),
	uint2(0x19080808u, 0x2b082b19u), uint2(0x192b1919u, 0x2b082b19u), uint2(0x082b082bu, 0x2b082b2bu), uint2(0x19192b08u, 0x2b082b2bu),
	uint2(0x19192b2bu, 0x2b082b2bu), uint2(0x2b08082bu, 0x2b082b2bu), uint2(0x2b2b082bu, 0x2b082b2bu), uint2(0x08080819u, 0x2b190808u),
	uint2(0x08081908u, 0x2b190808u), uint2(0x08082b19u, 0x2b190808u), uint2(0x08190808u, 0x2b190808u), uint2(0x0819082bu, 0x2b190808u),
	uint2(0x08191919u, 0x2b190808u), uint2(0x08192b08u, 0x2b190808u), uint2(0x082b1908u, 0x2b190808u), uint2(0x19080808u, 0x2b190808u),
	uint2(0x1908082bu, 0x2b190808u), uint2(0x19081919u, 0x2b190808u), uint2(0x19082b08u, 0x2b190808u), uint2(0x19190819u, 0x2b190808u),
	uint2(0x19191908u, 0x2b190808u), uint2(0x192b0808u, 0x2b190808u), uint2(0x2b080819u, 0x2b190808u), uint2(0x2b081908u, 0x2b190808u),
	uint2(0x2b190808u, 0x2b190808u), uint2(0x08080808u, 0x2b190819u), uint2(0x08081919u, 0x2b190819u), uint2(0x08190819u, 0x2b190819u),
	uint2(0x08191908u, 0x2b190819u), uint2(0x19080819u, 0x2b190819u), uint2(0x19081908u, 0x2b190819u), uint2(0x19190808u, 0x2b190819u),
	uint2(0x19192b2bu, 0x2b190819u), uint2(0x08080819u, 0x2b19082bu), uint2(0x08081908u, 0x2b19082bu), uint2(0x08190808u, 0x2b19082bu),
	uint2(0x19080808u, 0x2b19082bu), uint2(0x2b2b192bu, 0x2b19082bu), uint2(0x08080808u, 0x2b191908u), uint2(0x0808082bu, 0x2b191908u),
	uint2(0x08081919u, 0x2b191908u), uint2(0x08082b08u, 0x2b191908u), uint2(0x08190819u, 0x2b191908u), uint2(0x08191908u, 0x2b191908u),
	uint2(0x082b0808u, 0x2b191908u), uint2(0x19080819u, 0x2b191908u), uint2(0x19081908u, 0x2b191908u), uint2(0x19190808u, 0x2b191908u),
	uint2(0x2b080808u, 0x2b191908u), uint2(0x2b19192bu, 0x2b191908u), uint2(0x08080819u, 0x2b191919u), uint2(0x08081908u, 0x2b191919u),
	uint2(0x08190808u, 0x2b191919u), uint2(0x19080808u, 0x2b191919u), uint2(0x2b192b08u, 0x2b191919u), uint2(0x2b2b0819u, 0x2b191919u),
	uint2(0x08080808u, 0x2b19192bu), uint2(0x1908192bu, 0x2b19192bu), uint2(0x192b1908u, 0x2b19192bu), uint2(0x08080819u, 0x2b192b08u),
	uint2(0x08081908u, 0x2b192b08u), uint2(0x08190808u, 0x2b192b08u), uint2(0x082b192bu, 0x2b192b08u), uint2(0x19080808u, 0x2b192b08u),
	uint2(0x2b2b2b19u, 0x2b192b08u), uint2(0x08080808u, 0x2b192b19u), uint2(0x19082b19u, 0x2b192b19u), uint2(0x1919082bu, 0x2b192b19u),
	uint2(0x2b190808u, 0x2b192b2bu), uint2(0x08080808u, 0x2b2b0808u), uint2(0x08081919u, 0x2b2b0808u), uint2(0x08082b2bu, 0x2b2b0808u),
	uint2(0x08191908u, 0x2b2b0808u), uint2(0x082b082bu, 0x2b2b0808u), uint2(0x082b2b2bu, 0x2b2b0808u), uint2(0x19080819u, 0x2b2b0808u),
	uint2(0x19081908u, 0x2b2b0808u), uint2(0x19190808u, 0x2b2b0808u), uint2(0x2b2b082bu, 0x2b2b0808u), uint2(0x2b2b2b2bu, 0x2b2b0808u),
	uint2(0x19080808u, 0x2b2b0819u), uint2(0x192b1919u, 0x2b2b0819u), uint2(0x0808082bu, 0x2b2b082bu), uint2(0x08082b2bu, 0x2b2b082bu),
	uint2(0x082b082bu, 0x2b2b082bu), uint2(0x082b2b08u, 0x2b2b082bu), uint2(0x082b2b2bu, 0x2b2b082bu), uint2(0x2b08082bu, 0x2b2b082bu),
	uint2(0x2b082b08u, 0x2b2b082bu), uint2(0x2b082b2bu, 0x2b2b082bu), uint2(0x2b2b2b08u, 0x2b2b082bu), uint2(0x08080819u, 0x2b2b1908u),
	uint2(0x08081908u, 0x2b2b1908u), uint2(0x08190808u, 0x2b2b1908u), uint2(0x19080808u, 0x2b2b1908u), uint2(0x2b082b19u, 0x2b2b1908u),
	uint2(0x2b2b1908u, 0x2b2b1908u), uint2(0x08080808u, 0x2b2b1919u), uint2(0x08192b19u, 0x2b2b1919u), uint2(0x19190819u, 0x2b2b192bu),
	uint2(0x08082b2bu, 0x2b2b2b08u), uint2(0x082b2b08u, 0x2b2b2b08u), uint2(0x2b2b082bu, 0x2b2b2b08u), uint2(0x19191908u, 0x2b2b2b19u),
	uint2(0x2b08192bu, 0x2b2b2b19u), uint2(0x08082b08u, 0x2b2b2b2bu), uint2(0x08082b2bu, 0x2b2b2b2bu), uint2(0x082b0808u, 0x2b2b2b2bu),
	uint2(0x082b082bu, 0x2b2b2b2bu), uint2(0x082b2b08u, 0x2b2b2b2bu), uint2(0x2b082b08u, 0x2b2b2b2bu), uint2(0x2b2b2b2bu, 0x2b2b2b2bu),
};

constant ushort kIq1sGrid[2048] = {
	0x0000u, 0x0002u, 0x0005u, 0x0008u, 0x000au, 0x0011u, 0x0015u, 0x0020u,
	0x0022u, 0x0028u, 0x002au, 0x0045u, 0x0051u, 0x0054u, 0x0056u, 0x0065u,
	0x0080u, 0x0082u, 0x0088u, 0x008au, 0x0095u, 0x00a0u, 0x00a2u, 0x00a8u,
	0x00aau, 0x0104u, 0x0105u, 0x0111u, 0x0114u, 0x0116u, 0x0119u, 0x011au,
	0x0125u, 0x0141u, 0x0146u, 0x0149u, 0x0152u, 0x0155u, 0x015au, 0x0161u,
	0x0164u, 0x0166u, 0x0168u, 0x0185u, 0x0191u, 0x0194u, 0x0196u, 0x01a5u,
	0x0200u, 0x0202u, 0x0208u, 0x020au, 0x0215u, 0x0220u, 0x0222u, 0x0228u,
	0x022au, 0x0245u, 0x0251u, 0x0259u, 0x0264u, 0x0269u, 0x0280u, 0x0282u,
	0x0288u, 0x028au, 0x0291u, 0x0295u, 0x0299u, 0x02a0u, 0x02a2u, 0x02a8u,
	0x02aau, 0x0411u, 0x0414u, 0x0416u, 0x0425u, 0x0441u, 0x0449u, 0x0455u,
	0x045au, 0x0464u, 0x0465u, 0x0491u, 0x0499u, 0x04a5u, 0x0501u, 0x0504u,
	0x0505u, 0x0506u, 0x0515u, 0x0518u, 0x051au, 0x0529u, 0x0540u, 0x0545u,
	0x054au, 0x0550u, 0x0551u, 0x0554u, 0x0555u, 0x0556u, 0x0559u, 0x0560u,
	0x0562u, 0x0565u, 0x0568u, 0x056au, 0x0581u, 0x0591u, 0x0595u, 0x0598u,
	0x059au, 0x05a1u, 0x05a4u, 0x05a5u, 0x05a6u, 0x05a9u, 0x0614u, 0x0619u,
	0x0641u, 0x0644u, 0x0650u, 0x0652u, 0x0655u, 0x0658u, 0x0660u, 0x0661u,
	0x0666u, 0x0669u, 0x0685u, 0x0691u, 0x0694u, 0x0699u, 0x0800u, 0x0802u,
	0x0808u, 0x080au, 0x0815u, 0x0820u, 0x0822u, 0x0828u, 0x082au, 0x0845u,
	0x0851u, 0x0856u, 0x0865u, 0x0880u, 0x0882u, 0x0888u, 0x088au, 0x0895u,
	0x08a0u, 0x08a2u, 0x08a8u, 0x08aau, 0x0905u, 0x0911u, 0x0914u, 0x0919u,
	0x0924u, 0x0925u, 0x0941u, 0x0950u, 0x0951u, 0x0955u, 0x0961u, 0x0964u,
	0x0969u, 0x0991u, 0x0994u, 0x0996u, 0x0999u, 0x09a5u, 0x0a00u, 0x0a02u,
	0x0a08u, 0x0a0au, 0x0a15u, 0x0a20u, 0x0a22u, 0x0a28u, 0x0a2au, 0x0a45u,
	0x0a51u, 0x0a59u, 0x0a61u, 0x0a65u, 0x0a80u, 0x0a82u, 0x0a85u, 0x0a88u,
	0x0a8au, 0x0a95u, 0x0aa0u, 0x0aa2u, 0x0aa8u, 0x0aaau, 0x1010u, 0x1011u,
	0x1014u, 0x1019u, 0x1024u, 0x1025u, 0x1041u, 0x1044u, 0x1050u, 0x1055u,
	0x1058u, 0x1061u, 0x1064u, 0x1065u, 0x1069u, 0x1091u, 0x1094u, 0x1096u,
	0x10a1u, 0x10a5u, 0x1101u, 0x1104u, 0x1106u, 0x1109u, 0x1110u, 0x1112u,
	0x1115u, 0x1118u, 0x1121u, 0x1124u, 0x1129u, 0x1145u, 0x114au, 0x1150u,
	0x1151u, 0x1152u, 0x1154u, 0x1155u, 0x1156u, 0x1159u, 0x1160u, 0x1165u,
	0x1184u, 0x1192u, 0x1195u, 0x11a1u, 0x11a4u, 0x1211u, 0x1214u, 0x1216u,
	0x1225u, 0x1240u, 0x1246u, 0x1249u, 0x1252u, 0x1255u, 0x1258u, 0x125au,
	0x1264u, 0x1266u, 0x1285u, 0x1291u, 0x1294u, 0x1296u, 0x12a5u, 0x1401u,
	0x1406u, 0x1409u, 0x1414u, 0x1415u, 0x1418u, 0x1419u, 0x1421u, 0x1426u,
	0x1441u, 0x1445u, 0x1446u, 0x1448u, 0x144au, 0x1451u, 0x1454u, 0x1455u,
	0x1456u, 0x1459u, 0x1462u, 0x1465u, 0x1468u, 0x1484u, 0x1489u, 0x1490u,
	0x1494u, 0x1495u, 0x1498u, 0x1499u, 0x149au, 0x14a1u, 0x14a4u, 0x14a5u,
	0x14a9u, 0x1502u, 0x1505u, 0x150au, 0x1511u, 0x1514u, 0x1515u, 0x1516u,
	0x1519u, 0x1520u, 0x1522u, 0x1525u, 0x1528u, 0x152au, 0x1541u, 0x1544u,
	0x1545u, 0x1546u, 0x1551u, 0x1552u, 0x1554u, 0x1555u, 0x1556u, 0x1559u,
	0x155au, 0x1561u, 0x1564u, 0x1565u, 0x1566u, 0x1569u, 0x1580u, 0x1582u,
	0x1584u, 0x1585u, 0x1588u, 0x158au, 0x1590u, 0x1591u, 0x1594u, 0x1595u,
	0x1596u, 0x1599u, 0x159au, 0x15a0u, 0x15a2u, 0x15a5u, 0x1601u, 0x1604u,
	0x1605u, 0x1606u, 0x1615u, 0x1616u, 0x1618u, 0x161au, 0x1621u, 0x1626u,
	0x1640u, 0x1642u, 0x1644u, 0x1645u, 0x1648u, 0x164au, 0x1651u, 0x1655u,
	0x1656u, 0x1658u, 0x1659u, 0x1661u, 0x1664u, 0x1665u, 0x1668u, 0x1669u,
	0x166au, 0x1686u, 0x168au, 0x1692u, 0x1695u, 0x16a4u, 0x16a9u, 0x1811u,
	0x1816u, 0x1825u, 0x1841u, 0x1844u, 0x1846u, 0x1849u, 0x1850u, 0x1855u,
	0x1858u, 0x185au, 0x1860u, 0x1861u, 0x1864u, 0x1866u, 0x1869u, 0x1885u,
	0x1891u, 0x1894u, 0x18a5u, 0x1910u, 0x1912u, 0x1915u, 0x191au, 0x1921u,
	0x1925u, 0x1942u, 0x1944u, 0x1945u, 0x1948u, 0x1951u, 0x1954u, 0x1955u,
	0x1956u, 0x1959u, 0x195au, 0x1960u, 0x1965u, 0x196au, 0x1989u, 0x1991u,
	0x1992u, 0x1995u, 0x1998u, 0x19a1u, 0x19a6u, 0x19a9u, 0x1a09u, 0x1a16u,
	0x1a24u, 0x1a26u, 0x1a44u, 0x1a46u, 0x1a49u, 0x1a50u, 0x1a52u, 0x1a55u,
	0x1a58u, 0x1a61u, 0x1a66u, 0x1a69u, 0x1a85u, 0x1a91u, 0x1a96u, 0x1a9au,
	0x2000u, 0x2002u, 0x2008u, 0x200au, 0x2015u, 0x2020u, 0x2022u, 0x2025u,
	0x2028u, 0x202au, 0x2045u, 0x2051u, 0x2059u, 0x2061u, 0x2065u, 0x2080u,
	0x2082u, 0x2088u, 0x208au, 0x2095u, 0x20a0u, 0x20a2u, 0x20a5u, 0x20a8u,
	0x20aau, 0x2105u, 0x2111u, 0x2114u, 0x2119u, 0x2125u, 0x2142u, 0x2144u,
	0x2149u, 0x2155u, 0x2158u, 0x215au, 0x2161u, 0x2164u, 0x2165u, 0x2166u,
	0x2185u, 0x2190u, 0x2196u, 0x2199u, 0x21a5u, 0x2201u, 0x2208u, 0x220au,
	0x2211u, 0x2215u, 0x2220u, 0x2222u, 0x2228u, 0x222au, 0x2245u, 0x2251u,
	0x2256u, 0x2259u, 0x2265u, 0x2281u, 0x2288u, 0x228au, 0x2291u, 0x2295u,
	0x22a0u, 0x22a2u, 0x22a8u, 0x22aau, 0x2405u, 0x2414u, 0x2416u, 0x2419u,
	0x2425u, 0x2444u, 0x2445u, 0x2446u, 0x2449u, 0x2452u, 0x2455u, 0x2458u,
	0x245au, 0x2466u, 0x2485u, 0x2491u, 0x2494u, 0x2499u, 0x24a1u, 0x24a5u,
	0x2509u, 0x2515u, 0x2521u, 0x2529u, 0x2540u, 0x2545u, 0x2548u, 0x2551u,
	0x2554u, 0x2555u, 0x2559u, 0x2562u, 0x2565u, 0x2568u, 0x2589u, 0x2590u,
	0x2594u, 0x2595u, 0x2598u, 0x259au, 0x25a1u, 0x25a4u, 0x25a6u, 0x25a9u,
	0x2605u, 0x2610u, 0x2612u, 0x2619u, 0x2625u, 0x2641u, 0x2649u, 0x2655u,
	0x2660u, 0x2661u, 0x2669u, 0x2684u, 0x2686u, 0x2690u, 0x269au, 0x2800u,
	0x2802u, 0x2808u, 0x280au, 0x2815u, 0x2820u, 0x2822u, 0x2828u, 0x282au,
	0x2845u, 0x2851u, 0x2854u, 0x2865u, 0x2880u, 0x2882u, 0x2888u, 0x288au,
	0x28a0u, 0x28a2u, 0x28a8u, 0x28aau, 0x2909u, 0x2911u, 0x2914u, 0x2919u,
	0x2925u, 0x2946u, 0x2949u, 0x2952u, 0x2955u, 0x2961u, 0x2964u, 0x2966u,
	0x2969u, 0x2985u, 0x2990u, 0x2996u, 0x2999u, 0x29a4u, 0x29a5u, 0x2a00u,
	0x2a02u, 0x2a08u, 0x2a0au, 0x2a20u, 0x2a22u, 0x2a28u, 0x2a2au, 0x2a45u,
	0x2a51u, 0x2a56u, 0x2a59u, 0x2a65u, 0x2a80u, 0x2a82u, 0x2a88u, 0x2a8au,
	0x2a95u, 0x2aa0u, 0x2aa2u, 0x2aa8u, 0x2aaau, 0x4005u, 0x4011u, 0x4016u,
	0x4025u, 0x4049u, 0x4052u, 0x4055u, 0x4058u, 0x405au, 0x4061u, 0x4064u,
	0x4066u, 0x4094u, 0x4099u, 0x40a1u, 0x40a6u, 0x4100u, 0x4101u, 0x4104u,
	0x4106u, 0x4109u, 0x4112u, 0x4115u, 0x4116u, 0x4118u, 0x411au, 0x4121u,
	0x4126u, 0x4129u, 0x4145u, 0x4148u, 0x414au, 0x4151u, 0x4154u, 0x4155u,
	0x4156u, 0x4159u, 0x415au, 0x4165u, 0x4168u, 0x416au, 0x4181u, 0x4184u,
	0x4186u, 0x4190u, 0x4192u, 0x4195u, 0x41a0u, 0x41a1u, 0x41a2u, 0x4205u,
	0x4211u, 0x4214u, 0x4216u, 0x4225u, 0x4241u, 0x4252u, 0x4255u, 0x425au,
	0x4264u, 0x4269u, 0x4289u, 0x4294u, 0x42a5u, 0x4401u, 0x4415u, 0x4419u,
	0x4429u, 0x4445u, 0x4448u, 0x444au, 0x4451u, 0x4454u, 0x4455u, 0x4456u,
	0x4461u, 0x4462u, 0x4465u, 0x4468u, 0x446au, 0x4481u, 0x4486u, 0x4489u,
	0x4490u, 0x4492u, 0x4495u, 0x44a0u, 0x44a1u, 0x44a9u, 0x4501u, 0x4502u,
	0x4505u, 0x450au, 0x4511u, 0x4514u, 0x4515u, 0x4516u, 0x4519u, 0x4520u,
	0x4525u, 0x452au, 0x4541u, 0x4544u, 0x4545u, 0x4546u, 0x4549u, 0x4550u,
	0x4551u, 0x4554u, 0x4555u, 0x4556u, 0x4558u, 0x4559u, 0x4561u, 0x4564u,
	0x4565u, 0x4566u, 0x4569u, 0x4582u, 0x4584u, 0x4585u, 0x4588u, 0x4591u,
	0x4594u, 0x4595u, 0x4596u, 0x4599u, 0x459au, 0x45a5u, 0x45a8u, 0x45aau,
	0x4601u, 0x4605u, 0x4609u, 0x4614u, 0x4615u, 0x4618u, 0x461au, 0x4621u,
	0x4624u, 0x4629u, 0x4640u, 0x4642u, 0x4645u, 0x4648u, 0x4650u, 0x4651u,
	0x4652u, 0x4655u, 0x4656u, 0x4659u, 0x4662u, 0x4665u, 0x4668u, 0x4681u,
	0x4685u, 0x468au, 0x4694u, 0x4695u, 0x46a1u, 0x46a4u, 0x46a6u, 0x4805u,
	0x4811u, 0x4815u, 0x481au, 0x4825u, 0x4842u, 0x4849u, 0x4850u, 0x4855u,
	0x4858u, 0x4861u, 0x4864u, 0x4866u, 0x4869u, 0x4885u, 0x4891u, 0x4894u,
	0x4896u, 0x4899u, 0x48a5u, 0x4901u, 0x4905u, 0x4906u, 0x490au, 0x4910u,
	0x4914u, 0x4915u, 0x4918u, 0x4921u, 0x4924u, 0x4926u, 0x4940u, 0x4945u,
	0x494au, 0x4951u, 0x4952u, 0x4954u, 0x4955u, 0x4956u, 0x4959u, 0x4960u,
	0x4962u, 0x4965u, 0x4966u, 0x496au, 0x4986u, 0x4989u, 0x4992u, 0x4995u,
	0x4996u, 0x4998u, 0x49a1u, 0x49a4u, 0x49a6u, 0x49a9u, 0x4a16u, 0x4a44u,
	0x4a46u, 0x4a49u, 0x4a55u, 0x4a58u, 0x4a5au, 0x4a64u, 0x4a69u, 0x4a94u,
	0x4aa5u, 0x5001u, 0x5004u, 0x5005u, 0x5006u, 0x5009u, 0x5012u, 0x5015u,
	0x501au, 0x5021u, 0x5024u, 0x5029u, 0x5040u, 0x5045u, 0x5048u, 0x5051u,
	0x5054u, 0x5055u, 0x5056u, 0x5059u, 0x5065u, 0x5068u, 0x5086u, 0x5089u,
	0x5095u, 0x5098u, 0x50a0u, 0x50a1u, 0x50a6u, 0x50a9u, 0x5105u, 0x5108u,
	0x5109u, 0x510au, 0x5111u, 0x5114u, 0x5115u, 0x5116u, 0x5118u, 0x5119u,
	0x5120u, 0x5125u, 0x5126u, 0x5128u, 0x512au, 0x5141u, 0x5144u, 0x5145u,
	0x5146u, 0x5149u, 0x5150u, 0x5151u, 0x5152u, 0x5154u, 0x5155u, 0x5156u,
	0x5158u, 0x5159u, 0x515au, 0x5161u, 0x5164u, 0x5165u, 0x5166u, 0x5169u,
	0x5182u, 0x5185u, 0x5191u, 0x5194u, 0x5195u, 0x5196u, 0x5199u, 0x51a0u,
	0x51a5u, 0x51aau, 0x5201u, 0x5206u, 0x5212u, 0x5215u, 0x521au, 0x5221u,
	0x5224u, 0x5242u, 0x5245u, 0x524au, 0x5251u, 0x5254u, 0x5255u, 0x5256u,
	0x5259u, 0x5262u, 0x5265u, 0x5285u, 0x5290u, 0x5292u, 0x5295u, 0x5299u,
	0x529au, 0x52a4u, 0x5404u, 0x5405u, 0x5411u, 0x5414u, 0x5415u, 0x5416u,
	0x5418u, 0x5419u, 0x5421u, 0x5425u, 0x5428u, 0x542au, 0x5441u, 0x5444u,
	0x5445u, 0x5446u, 0x5449u, 0x544au, 0x5450u, 0x5451u, 0x5454u, 0x5455u,
	0x5456u, 0x5458u, 0x5459u, 0x545au, 0x5461u, 0x5462u, 0x5464u, 0x5465u,
	0x5466u, 0x5469u, 0x5480u, 0x5488u, 0x548au, 0x5491u, 0x5494u, 0x5495u,
	0x5496u, 0x5499u, 0x54a1u, 0x54a4u, 0x54a5u, 0x54aau, 0x5501u, 0x5502u,
	0x5504u, 0x5505u, 0x5506u, 0x5509u, 0x5510u, 0x5511u, 0x5512u, 0x5514u,
	0x5515u, 0x5516u, 0x5519u, 0x551au, 0x5521u, 0x5524u, 0x5525u, 0x5526u,
	0x5529u, 0x5540u, 0x5541u, 0x5542u, 0x5544u, 0x5545u, 0x5546u, 0x5548u,
	0x5549u, 0x5550u, 0x5551u, 0x5552u, 0x5554u, 0x5555u, 0x5556u, 0x5558u,
	0x5559u, 0x555au, 0x5560u, 0x5561u, 0x5564u, 0x5565u, 0x5566u, 0x5568u,
	0x5569u, 0x556au, 0x5581u, 0x5584u, 0x5585u, 0x5589u, 0x558au, 0x5590u,
	0x5591u, 0x5594u, 0x5595u, 0x5596u, 0x5598u, 0x5599u, 0x55a1u, 0x55a4u,
	0x55a5u, 0x55a6u, 0x55a9u, 0x5600u, 0x5601u, 0x5602u, 0x5604u, 0x5606u,
	0x5608u, 0x5609u, 0x5611u, 0x5614u, 0x5615u, 0x5618u, 0x5619u, 0x5620u,
	0x5621u, 0x5622u, 0x5624u, 0x5625u, 0x5626u, 0x5628u, 0x5629u, 0x5641u,
	0x5645u, 0x5646u, 0x5648u, 0x5649u, 0x564au, 0x5650u, 0x5651u, 0x5652u,
	0x5654u, 0x5655u, 0x5656u, 0x5658u, 0x5659u, 0x565au, 0x5661u, 0x5664u,
	0x5665u, 0x5669u, 0x5682u, 0x5685u, 0x5686u, 0x5688u, 0x5689u, 0x568au,
	0x5691u, 0x5695u, 0x569au, 0x56a2u, 0x56a5u, 0x56a6u, 0x56a8u, 0x56a9u,
	0x5804u, 0x5805u, 0x5806u, 0x5809u, 0x5810u, 0x5815u, 0x5818u, 0x5821u,
	0x582au, 0x5845u, 0x5848u, 0x584au, 0x5851u, 0x5854u, 0x5855u, 0x5856u,
	0x5858u, 0x5859u, 0x5860u, 0x5862u, 0x5864u, 0x5865u, 0x5882u, 0x5889u,
	0x5890u, 0x5892u, 0x5895u, 0x5898u, 0x58a1u, 0x58a9u, 0x5901u, 0x5902u,
	0x5905u, 0x590au, 0x5911u, 0x5914u, 0x5915u, 0x5916u, 0x5919u, 0x5925u,
	0x5941u, 0x5944u, 0x5945u, 0x5946u, 0x5949u, 0x5950u, 0x5951u, 0x5952u,
	0x5954u, 0x5955u, 0x5956u, 0x5958u, 0x5959u, 0x595au, 0x5961u, 0x5964u,
	0x5965u, 0x5966u, 0x5969u, 0x5981u, 0x5985u, 0x5989u, 0x5991u, 0x5994u,
	0x5995u, 0x5996u, 0x5998u, 0x5999u, 0x59a5u, 0x5a04u, 0x5a08u, 0x5a15u,
	0x5a1au, 0x5a20u, 0x5a25u, 0x5a26u, 0x5a29u, 0x5a45u, 0x5a48u, 0x5a49u,
	0x5a51u, 0x5a55u, 0x5a56u, 0x5a58u, 0x5a59u, 0x5a62u, 0x5a65u, 0x5a68u,
	0x5a6au, 0x5a81u, 0x5a8au, 0x5a92u, 0x5a95u, 0x5a96u, 0x5a98u, 0x5a9au,
	0x5aa1u, 0x6005u, 0x6014u, 0x6016u, 0x6019u, 0x6025u, 0x6044u, 0x6050u,
	0x6055u, 0x6056u, 0x6058u, 0x605au, 0x6061u, 0x6064u, 0x6066u, 0x6069u,
	0x6081u, 0x6096u, 0x60a5u, 0x6101u, 0x6104u, 0x6106u, 0x6109u, 0x6112u,
	0x6115u, 0x6121u, 0x6122u, 0x6126u, 0x6129u, 0x6145u, 0x6149u, 0x6151u,
	0x6155u, 0x6156u, 0x6159u, 0x6165u, 0x6166u, 0x616au, 0x6184u, 0x618au,
	0x6192u, 0x6195u, 0x61a1u, 0x61a6u, 0x61a9u, 0x6211u, 0x6216u, 0x6219u,
	0x6240u, 0x6241u, 0x6246u, 0x6255u, 0x6256u, 0x6258u, 0x6260u, 0x6285u,
	0x6291u, 0x6296u, 0x62a5u, 0x6411u, 0x6412u, 0x6415u, 0x6416u, 0x641au,
	0x6421u, 0x6426u, 0x6429u, 0x6440u, 0x6442u, 0x6445u, 0x6448u, 0x644au,
	0x6451u, 0x6454u, 0x6455u, 0x6456u, 0x6459u, 0x645au, 0x6460u, 0x6462u,
	0x6465u, 0x6484u, 0x6485u, 0x6489u, 0x6490u, 0x6492u, 0x6494u, 0x6495u,
	0x6496u, 0x6498u, 0x649au, 0x64a1u, 0x64a4u, 0x64a9u, 0x6505u, 0x6508u,
	0x650au, 0x6511u, 0x6515u, 0x6516u, 0x6519u, 0x6544u, 0x6545u, 0x6546u,
	0x6549u, 0x6550u, 0x6551u, 0x6554u, 0x6555u, 0x6556u, 0x6559u, 0x6561u,
	0x6564u, 0x6565u, 0x6566u, 0x6569u, 0x6586u, 0x6589u, 0x658au, 0x6591u,
	0x6595u, 0x6596u, 0x6599u, 0x659au, 0x65a2u, 0x65a5u, 0x65a6u, 0x65a8u,
	0x6602u, 0x6609u, 0x6615u, 0x6620u, 0x6626u, 0x6628u, 0x6629u, 0x6640u,
	0x6645u, 0x6648u, 0x664au, 0x6651u, 0x6654u, 0x6655u, 0x6656u, 0x6658u,
	0x665au, 0x6660u, 0x6665u, 0x6668u, 0x6680u, 0x6682u, 0x6685u, 0x668au,
	0x6694u, 0x6696u, 0x6698u, 0x6699u, 0x66a0u, 0x66a4u, 0x66a6u, 0x66aau,
	0x6816u, 0x6819u, 0x6825u, 0x6841u, 0x6852u, 0x6855u, 0x685au, 0x6861u,
	0x6869u, 0x6885u, 0x6891u, 0x6898u, 0x68a6u, 0x6901u, 0x6904u, 0x6910u,
	0x6915u, 0x6921u, 0x6924u, 0x6926u, 0x6929u, 0x6940u, 0x6941u, 0x6945u,
	0x6946u, 0x6948u, 0x6951u, 0x6954u, 0x6955u, 0x6956u, 0x6959u, 0x6960u,
	0x6965u, 0x696au, 0x6982u, 0x6984u, 0x698au, 0x6995u, 0x69a1u, 0x69a4u,
	0x69a5u, 0x69a9u, 0x6a11u, 0x6a16u, 0x6a18u, 0x6a41u, 0x6a44u, 0x6a49u,
	0x6a50u, 0x6a55u, 0x6a58u, 0x6a5au, 0x6a64u, 0x6a65u, 0x6a69u, 0x6a86u,
	0x6a94u, 0x6a98u, 0x6a9au, 0x6aa6u, 0x8000u, 0x8002u, 0x8008u, 0x800au,
	0x8020u, 0x8022u, 0x8028u, 0x802au, 0x8045u, 0x8050u, 0x8051u, 0x8054u,
	0x8056u, 0x8059u, 0x8065u, 0x8080u, 0x8082u, 0x8088u, 0x808au, 0x8095u,
	0x80a0u, 0x80a2u, 0x80a8u, 0x80aau, 0x8105u, 0x8111u, 0x8114u, 0x8116u,
	0x8119u, 0x8125u, 0x8141u, 0x8144u, 0x8149u, 0x8150u, 0x8152u, 0x8155u,
	0x8156u, 0x8158u, 0x8159u, 0x8164u, 0x8166u, 0x8169u, 0x8185u, 0x8189u,
	0x8194u, 0x8196u, 0x8199u, 0x81a5u, 0x8200u, 0x8202u, 0x8208u, 0x820au,
	0x8215u, 0x8220u, 0x8222u, 0x8228u, 0x822au, 0x8251u, 0x8254u, 0x8259u,
	0x8265u, 0x8280u, 0x8282u, 0x8288u, 0x828au, 0x8295u, 0x82a0u, 0x82a2u,
	0x82a8u, 0x82aau, 0x8414u, 0x8419u, 0x8441u, 0x8444u, 0x8451u, 0x8455u,
	0x845au, 0x8461u, 0x8464u, 0x8469u, 0x8494u, 0x8499u, 0x8501u, 0x8509u,
	0x8512u, 0x8515u, 0x851au, 0x8526u, 0x8529u, 0x8540u, 0x8541u, 0x8545u,
	0x8548u, 0x8551u, 0x8554u, 0x8555u, 0x8556u, 0x8559u, 0x855au, 0x8565u,
	0x8566u, 0x8568u, 0x856au, 0x8581u, 0x8584u, 0x8586u, 0x8589u, 0x8590u,
	0x8592u, 0x8595u, 0x8598u, 0x85a6u, 0x8611u, 0x8616u, 0x8619u, 0x8625u,
	0x8641u, 0x8644u, 0x8649u, 0x864au, 0x8650u, 0x8655u, 0x8659u, 0x865au,
	0x8661u, 0x8666u, 0x866au, 0x8685u, 0x8691u, 0x869au, 0x86a4u, 0x8800u,
	0x8802u, 0x8808u, 0x880au, 0x8815u, 0x8820u, 0x8822u, 0x8828u, 0x882au,
	0x8841u, 0x8845u, 0x8851u, 0x8854u, 0x8859u, 0x8865u, 0x8869u, 0x8880u,
	0x8882u, 0x8888u, 0x888au, 0x8895u, 0x88a0u, 0x88a2u, 0x88a8u, 0x88aau,
	0x8905u, 0x8906u, 0x8911u, 0x8914u, 0x8916u, 0x8925u, 0x8941u, 0x8944u,
	0x8946u, 0x8949u, 0x8950u, 0x8952u, 0x8955u, 0x895au, 0x8961u, 0x8964u,
	0x8985u, 0x8996u, 0x8999u, 0x89a5u, 0x8a00u, 0x8a02u, 0x8a08u, 0x8a0au,
	0x8a15u, 0x8a20u, 0x8a22u, 0x8a28u, 0x8a2au, 0x8a45u, 0x8a51u, 0x8a54u,
	0x8a56u, 0x8a80u, 0x8a82u, 0x8a88u, 0x8a8au, 0x8a95u, 0x8aa0u, 0x8aa2u,
	0x8aa8u, 0x8aaau, 0x9005u, 0x9011u, 0x9016u, 0x9018u, 0x9019u, 0x9025u,
	0x9041u, 0x9046u, 0x9049u, 0x9055u, 0x9058u, 0x905au, 0x9069u, 0x906au,
	0x9085u, 0x9091u, 0x9094u, 0x9096u, 0x9099u, 0x90a5u, 0x9101u, 0x9104u,
	0x9106u, 0x9109u, 0x9110u, 0x9115u, 0x9118u, 0x911au, 0x9121u, 0x9124u,
	0x9126u, 0x9129u, 0x9140u, 0x9145u, 0x9150u, 0x9151u, 0x9154u, 0x9155u,
	0x9156u, 0x9159u, 0x9162u, 0x9165u, 0x9184u, 0x9186u, 0x9192u, 0x9195u,
	0x9198u, 0x91a1u, 0x91a4u, 0x91a6u, 0x91a9u, 0x9205u, 0x9211u, 0x9214u,
	0x9219u, 0x9225u, 0x9244u, 0x9246u, 0x9249u, 0x9250u, 0x9252u, 0x9255u,
	0x9258u, 0x9266u, 0x9269u, 0x9285u, 0x9294u, 0x9296u, 0x92a9u, 0x9401u,
	0x9404u, 0x9406u, 0x9410u, 0x9415u, 0x9418u, 0x9426u, 0x9440u, 0x944au,
	0x9451u, 0x9454u, 0x9455u, 0x9456u, 0x9458u, 0x9459u, 0x9460u, 0x9461u,
	0x9462u, 0x9465u, 0x9484u, 0x9486u, 0x9492u, 0x9494u, 0x9495u, 0x9498u,
	0x94a1u, 0x94a9u, 0x9500u, 0x9505u, 0x9508u, 0x950au, 0x9510u, 0x9511u,
	0x9514u, 0x9515u, 0x9516u, 0x9519u, 0x9521u, 0x9525u, 0x9529u, 0x952au,
	0x9541u, 0x9544u, 0x9545u, 0x9546u, 0x9549u, 0x9550u, 0x9551u, 0x9552u,
	0x9554u, 0x9555u, 0x9556u, 0x9558u, 0x9559u, 0x955au, 0x9561u, 0x9564u,
	0x9565u, 0x9566u, 0x9569u, 0x9581u, 0x9585u, 0x9588u, 0x9591u, 0x9592u,
	0x9594u, 0x9595u, 0x9596u, 0x9599u, 0x959au, 0x95a0u, 0x95a2u, 0x95a5u,
	0x95a8u, 0x95aau, 0x9601u, 0x9604u, 0x9610u, 0x9615u, 0x9619u, 0x9620u,
	0x9626u, 0x9629u, 0x9645u, 0x9648u, 0x9649u, 0x9651u, 0x9652u, 0x9655u,
	0x9656u, 0x9659u, 0x9665u, 0x9668u, 0x9682u, 0x9684u, 0x9689u, 0x968au,
	0x9692u, 0x9694u, 0x9695u, 0x96a4u, 0x96a6u, 0x96a9u, 0x9805u, 0x9816u,
	0x9819u, 0x9825u, 0x9841u, 0x9846u, 0x9850u, 0x9852u, 0x9855u, 0x9856u,
	0x985au, 0x9864u, 0x9865u, 0x9885u, 0x9891u, 0x9896u, 0x9899u, 0x98a5u,
	0x9904u, 0x9906u, 0x9909u, 0x9910u, 0x9912u, 0x9915u, 0x9918u, 0x991au,
	0x9920u, 0x9921u, 0x9924u, 0x9926u, 0x9940u, 0x9942u, 0x9945u, 0x9948u,
	0x994au, 0x9951u, 0x9954u, 0x9955u, 0x9956u, 0x9959u, 0x9962u, 0x9965u,
	0x9966u, 0x996au, 0x9981u, 0x9984u, 0x9990u, 0x9992u, 0x9995u, 0x999au,
	0x99a1u, 0x99a6u, 0x9a05u, 0x9a15u, 0x9a25u, 0x9a44u, 0x9a46u, 0x9a49u,
	0x9a50u, 0x9a55u, 0x9a58u, 0x9a61u, 0x9a85u, 0x9a91u, 0x9a94u, 0x9a95u,
	0x9a96u, 0xa000u, 0xa002u, 0xa008u, 0xa00au, 0xa015u, 0xa020u, 0xa022u,
	0xa028u, 0xa02au, 0xa045u, 0xa051u, 0xa054u, 0xa056u, 0xa059u, 0xa080u,
	0xa082u, 0xa088u, 0xa08au, 0xa095u, 0xa0a0u, 0xa0a2u, 0xa0a8u, 0xa0aau,
	0xa105u, 0xa109u, 0xa111u, 0xa114u, 0xa116u, 0xa119u, 0xa11au, 0xa146u,
	0xa149u, 0xa151u, 0xa155u, 0xa158u, 0xa15au, 0xa161u, 0xa164u, 0xa185u,
	0xa190u, 0xa192u, 0xa196u, 0xa199u, 0xa202u, 0xa208u, 0xa20au, 0xa210u,
	0xa219u, 0xa222u, 0xa228u, 0xa22au, 0xa245u, 0xa251u, 0xa256u, 0xa259u,
	0xa265u, 0xa280u, 0xa282u, 0xa288u, 0xa28au, 0xa295u, 0xa2a0u, 0xa2a2u,
	0xa2a8u, 0xa2aau, 0xa419u, 0xa425u, 0xa441u, 0xa444u, 0xa450u, 0xa454u,
	0xa455u, 0xa458u, 0xa45au, 0xa461u, 0xa465u, 0xa466u, 0xa468u, 0xa469u,
	0xa485u, 0xa506u, 0xa509u, 0xa510u, 0xa512u, 0xa515u, 0xa518u, 0xa526u,
	0xa529u, 0xa542u, 0xa545u, 0xa551u, 0xa554u, 0xa555u, 0xa556u, 0xa559u,
	0xa565u, 0xa56au, 0xa581u, 0xa584u, 0xa585u, 0xa586u, 0xa589u, 0xa592u,
	0xa595u, 0xa598u, 0xa605u, 0xa611u, 0xa616u, 0xa61au, 0xa621u, 0xa625u,
	0xa644u, 0xa646u, 0xa64au, 0xa652u, 0xa655u, 0xa656u, 0xa658u, 0xa660u,
	0xa662u, 0xa686u, 0xa690u, 0xa695u, 0xa696u, 0xa699u, 0xa6a1u, 0xa6a4u,
	0xa6a6u, 0xa800u, 0xa802u, 0xa808u, 0xa80au, 0xa820u, 0xa822u, 0xa828u,
	0xa82au, 0xa851u, 0xa854u, 0xa856u, 0xa859u, 0xa880u, 0xa882u, 0xa888u,
	0xa88au, 0xa895u, 0xa8a0u, 0xa8a2u, 0xa8a8u, 0xa8aau, 0xa905u, 0xa914u,
	0xa919u, 0xa921u, 0xa925u, 0xa941u, 0xa950u, 0xa955u, 0xa95au, 0xa961u,
	0xa966u, 0xa969u, 0xa990u, 0xa996u, 0xaa00u, 0xaa02u, 0xaa08u, 0xaa0au,
	0xaa20u, 0xaa22u, 0xaa28u, 0xaa2au, 0xaa51u, 0xaa54u, 0xaa56u, 0xaa80u,
	0xaa82u, 0xaa88u, 0xaa8au, 0xaa95u, 0xaaa0u, 0xaaa2u, 0xaaa8u, 0xaaaau,
};

/* Codebook word `g` (four magnitude bytes, byte 0 first) with bits 0..3 of `signs` applied (set bit: negative). */
inline float4 iq_signed_grid4(uint g, uint signs)
{
	const float4 mag = float4(float(g & 0xFFu), float((g >> 8) & 0xFFu),
				  float((g >> 16) & 0xFFu), float(g >> 24));
	const float4 sgn = float4(1.0f - 2.0f * float(signs & 1u),
				  1.0f - 2.0f * float((signs >> 1) & 1u),
				  1.0f - 2.0f * float((signs >> 2) & 1u),
				  1.0f - 2.0f * float((signs >> 3) & 1u));
	return mag * sgn;
}

template <uint QTYPE>
inline void ggml_lane_decode8(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb);

/*
 * Q2_K: scales[16] (low nibble: scale, high nibble: min) | qs[64] | half d | half dmin.
 * Element e = 128n + 32j + 16h + l (n, h in {0, 1}, j in 0..3, l in 0..15) is
 * d * (scales[e >> 4] & 15) * ((qs[32n + 16h + l] >> 2j) & 3) - dmin * (scales[e >> 4] >> 4).
 */
template <>
inline void ggml_lane_decode8<GGML_Q2_K>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const half2 dm  = *(device const half2 *)(blk + 80u);
	const uint  sc  = uint(blk[s >> 1]);
	const float dl  = float(dm.x) * float(sc & 0x0Fu);
	const float ml  = float(dm.y) * float(sc >> 4);
	device const uint *q = (device const uint *)(blk + 16u + (s >> 4) * 32u + (s & 3u) * 8u);
	const uint shift = ((s >> 2) & 3u) * 2u;
	const uint qa    = q[0] >> shift;
	const uint qb    = q[1] >> shift;
	wa = float4(float(qa & 3u), float((qa >> 8) & 3u), float((qa >> 16) & 3u), float((qa >> 24) & 3u)) * dl - ml;
	wb = float4(float(qb & 3u), float((qb >> 8) & 3u), float((qb >> 16) & 3u), float((qb >> 24) & 3u)) * dl - ml;
}

/*
 * Q3_K: hmask[32] | qs[64] | scales[12] (16 x 6-bit, biased by 32) | half d.
 * Element e = 128n + 32j + 16h + l is d * (scale[e >> 4] - 32) * (q3 - 4) with
 * q3 = ((qs[32n + 16h + l] >> 2j) & 3) | (((hmask[16h + l] >> (4n + j)) & 1) << 2).
 * Scale i has group = i >> 2 and member = i & 3: its low 4 bits are the low (groups 0, 1) or
 * high (groups 2, 3) nibble of scales[4 * (group & 1) + member], its top 2 bits are bits
 * 2 * group and 2 * group + 1 of scales[8 + member].
 */
template <>
inline void ggml_lane_decode8<GGML_Q3_K>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const uint is = s >> 1;
	const uint gg = is >> 2;
	const uint j  = is & 3u;
	const uint lb = uint(blk[96u + ((gg & 1u) << 2) + j]);
	const uint lo = (gg >= 2u) ? (lb >> 4) : (lb & 0x0Fu);
	const uint hi = (uint(blk[104u + j]) >> (2u * gg)) & 3u;
	const float dl = float(*(device const half *)(blk + 108u)) * float(int(lo | (hi << 4)) - 32);
	const uint grp = s >> 2;
	device const ushort *qp = (device const ushort *)(blk + 32u + (grp >> 2) * 32u + (s & 3u) * 8u);
	device const ushort *hp = (device const ushort *)(blk + (s & 3u) * 8u);
	const uint shift = (grp & 3u) * 2u;
	float v[8];
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint qq = uint(qp[i]) >> shift;
		const uint hh = uint(hp[i]) >> grp;
		v[2u * i]      = dl * float(int((qq & 3u) | ((hh & 1u) << 2)) - 4);
		v[2u * i + 1u] = dl * float(int(((qq >> 8) & 3u) | (((hh >> 8) & 1u) << 2)) - 4);
	}
	wa = float4(v[0], v[1], v[2], v[3]);
	wb = float4(v[4], v[5], v[6], v[7]);
}

/*
 * IQ3_XXS: half d | qs[64] (codebook indices) | 8 x u32 {4 x 7-bit ksigns index, 4-bit scale << 28}.
 * 32-element group g = e >> 5 and slice l = (e >> 3) & 3 use codebook words qs[8g + 2l] and
 * qs[8g + 2l + 1] and ksigns[(aux32[g] >> 7l) & 127]; weights are d * (0.5 + scale) * 0.5 * grid * sign.
 */
template <>
inline void ggml_lane_decode8<GGML_IQ3_XXS>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const uint g = s >> 2;
	const uint l = s & 3u;
	device const ushort *ax = (device const ushort *)(blk + 66u + g * 4u);
	const uint aux32 = uint(ax[0]) | (uint(ax[1]) << 16);
	const float db   = float(*(device const half *)blk) * (0.5f + float(aux32 >> 28)) * 0.5f;
	const uint qq    = uint(*(device const ushort *)(blk + 2u + g * 8u + l * 2u));
	const uint signs = uint(kIqSigns[(aux32 >> (7u * l)) & 127u]);
	wa = db * iq_signed_grid4(kIq3xxsGrid[qq & 0xFFu], signs & 0x0Fu);
	wb = db * iq_signed_grid4(kIq3xxsGrid[qq >> 8], signs >> 4);
}

/*
 * IQ3_S: half d | qs[64] (low 8 index bits) | qh[8] (bit i of qh[g] is bit 8 of the index of
 * qs[8g + i]) | signs[32] (explicit sign bits) | scales[4] (8 x 4-bit). 32-element group
 * g = e >> 5 uses scale nibble g & 1 of scales[g >> 1]; weights are d * (1 + 2 * scale) * grid * sign.
 */
template <>
inline void ggml_lane_decode8<GGML_IQ3_S>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const uint g  = s >> 2;
	const uint l  = s & 3u;
	const uint sc = (uint(blk[106u + (g >> 1)]) >> ((g & 1u) * 4u)) & 0x0Fu;
	const float db   = float(*(device const half *)blk) * float(1u + 2u * sc);
	const uint high  = uint(blk[66u + g]);
	const uint qq    = uint(*(device const ushort *)(blk + 2u + g * 8u + l * 2u));
	const uint idx1  = (qq & 0xFFu) | ((high << (8u - 2u * l)) & 256u);
	const uint idx2  = (qq >> 8)    | ((high << (7u - 2u * l)) & 256u);
	const uint signs = uint(blk[74u + g * 4u + l]);
	wa = db * iq_signed_grid4(kIq3sGrid[idx1], signs & 0x0Fu);
	wb = db * iq_signed_grid4(kIq3sGrid[idx2], signs >> 4);
}

/*
 * IQ4_XS: half d | u16 scales_h | scales_l[4] | qs[128]. 32-element group g = e >> 5 has the
 * 6-bit scale ls = nibble g & 1 of scales_l[g >> 1] | (2 bits of scales_h at 2g) << 4 and 16
 * bytes qs[16g + i] whose low nibbles are elements 0..15 and high nibbles elements 16..31 of
 * the group; weights are d * (ls - 32) * kvalues_iq4nl[nibble].
 */
template <>
inline void ggml_lane_decode8<GGML_IQ4_XS>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const uint g  = s >> 2;
	const uint p0 = (s & 3u) * 8u;
	const uint sh = uint(*(device const ushort *)(blk + 2u));
	const uint ls = ((uint(blk[4u + (g >> 1)]) >> ((g & 1u) * 4u)) & 0x0Fu) | (((sh >> (2u * g)) & 3u) << 4);
	const float dl = float(*(device const half *)blk) * float(int(ls) - 32);
	device const uint *q = (device const uint *)(blk + 8u + g * 16u + (p0 & 15u));
	const uint nib = (p0 >> 4) * 4u;
	const uint qa  = q[0] >> nib;
	const uint qb  = q[1] >> nib;
	wa = dl * float4(float(int(kvalues_iq4nl[qa & 0x0Fu])), float(int(kvalues_iq4nl[(qa >> 8) & 0x0Fu])),
			 float(int(kvalues_iq4nl[(qa >> 16) & 0x0Fu])), float(int(kvalues_iq4nl[(qa >> 24) & 0x0Fu])));
	wb = dl * float4(float(int(kvalues_iq4nl[qb & 0x0Fu])), float(int(kvalues_iq4nl[(qb >> 8) & 0x0Fu])),
			 float(int(kvalues_iq4nl[(qb >> 16) & 0x0Fu])), float(int(kvalues_iq4nl[(qb >> 24) & 0x0Fu])));
}

inline void iq1_decode_word(uint gw, float dl, float delta, thread float4 &wa, thread float4 &wb)
{
	wa = dl * (float4(float(int(gw & 3u) - 1),
			  float(int((gw >> 2) & 3u) - 1),
			  float(int((gw >> 4) & 3u) - 1),
			  float(int((gw >> 6) & 3u) - 1)) + delta);
	wb = dl * (float4(float(int((gw >> 8) & 3u) - 1),
			  float(int((gw >> 10) & 3u) - 1),
			  float(int((gw >> 12) & 3u) - 1),
			  float(int((gw >> 14) & 3u) - 1)) + delta);
}

/* IQ2_XXS: half d | qs[32 u16] (8 sub-blocks of 8 B: 4 grid indices + 32-bit signs/scale) */
template <>
inline void ggml_lane_decode8<GGML_IQ2_XXS>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const uint ib32 = s >> 2;
	const uint l    = s & 3u;
	device const ushort *ax = (device const ushort *)(blk + 2u + ib32 * 8u);
	const uint aux0  = uint(ax[0]) | (uint(ax[1]) << 16);
	const uint aux1  = uint(ax[2]) | (uint(ax[3]) << 16);
	const float db   = float(*(device const half *)blk) * (0.5f + float(aux1 >> 28)) * 0.25f;
	const uint2 g    = kIq2xxsGrid[(aux0 >> (8u * l)) & 0xFFu];
	const uint signs = uint(kIqSigns[(aux1 >> (7u * l)) & 127u]);
	wa = db * iq_signed_grid4(g.x, signs & 0x0Fu);
	wb = db * iq_signed_grid4(g.y, signs >> 4);
}

/* IQ2_XS: half d | qs[32 u16] (low 9b grid, high 7b sign idx) | scales[8] */
template <>
inline void ggml_lane_decode8<GGML_IQ2_XS>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const uint ib32  = s >> 2;
	const uint l     = s & 3u;
	const uint sc    = uint(blk[66u + ib32]);
	const uint s_nib = (l < 2u) ? (sc & 0x0Fu) : (sc >> 4);
	const float dl   = float(*(device const half *)blk) * (0.5f + float(s_nib)) * 0.25f;
	const uint q     = uint(*(device const ushort *)(blk + 2u + ib32 * 8u + l * 2u));
	const uint2 g    = kIq2xsGrid[q & 511u];
	const uint signs = uint(kIqSigns[q >> 9]);
	wa = dl * iq_signed_grid4(g.x, signs & 0x0Fu);
	wb = dl * iq_signed_grid4(g.y, signs >> 4);
}

/* IQ1_S: half d | qs[32] | qh[8 u16] (4x3b grid high + 3b scale + 1b delta sign) */
template <>
inline void ggml_lane_decode8<GGML_IQ1_S>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const uint ib    = s >> 2;
	const uint l     = s & 3u;
	const uint h     = uint(*(device const ushort *)(blk + 34u + 2u * ib));
	const float dl   = float(*(device const half *)blk) * float(2u * ((h >> 12) & 7u) + 1u);
	const float delt = (h & 0x8000u) ? -0.125f : 0.125f;
	const uint idx   = uint(blk[2u + ib * 4u + l]) | (((h >> (3u * l)) & 7u) << 8);
	iq1_decode_word(uint(kIq1sGrid[idx]), dl, delt, wa, wb);
}

/* IQ2_S: half d | qs[32] | signs[32] | qh[8] | scales[8] */
template <>
inline void ggml_lane_decode8<GGML_IQ2_S>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const uint ib32  = s >> 2;
	const uint l     = s & 3u;
	const uint sc    = uint(blk[74u + ib32]);
	const uint s_nib = (l < 2u) ? (sc & 0x0Fu) : (sc >> 4);
	const float dl   = float(*(device const half *)blk) * (0.5f + float(s_nib)) * 0.25f;
	const uint idx   = uint(blk[2u + ib32 * 4u + l]) |
			   ((uint(blk[66u + ib32]) << (8u - 2u * l)) & 0x300u);
	const uint sg    = uint(blk[34u + ib32 * 4u + l]);
	const uint2 g    = kIq2sGrid[idx];
	wa = dl * iq_signed_grid4(g.x, sg & 0x0Fu);
	wb = dl * iq_signed_grid4(g.y, sg >> 4);
}

/* IQ1_M: qs[32] | qh[16] | scales[4 u16] */
template <>
inline void ggml_lane_decode8<GGML_IQ1_M>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	device const ushort *scp = (device const ushort *)(blk + 48u);
	const ushort d_u16 = ushort((scp[0] >> 12) |
				    ((scp[1] >> 8) & 0x00F0u) |
				    ((scp[2] >> 4) & 0x0F00u) |
				    (scp[3] & 0xF000u));
	const float d    = float(as_type<half>(d_u16));
	const uint ib    = s >> 2;
	const uint l     = s & 3u;
	const uint sw    = uint(scp[ib >> 1]);
	const uint shift = 6u * (ib & 1u) + ((l >= 2u) ? 3u : 0u);
	const float dl   = d * float(2u * ((sw >> shift) & 7u) + 1u);
	const uint qh_b  = uint(blk[32u + ib * 2u + (l >> 1)]);
	const uint qs_b  = uint(blk[ib * 4u + l]);
	const uint idx   = qs_b | (((l & 1u) == 0u) ? ((qh_b << 8) & 0x700u) : ((qh_b << 4) & 0x700u));
	const float delt = (qh_b & ((l & 1u) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
	iq1_decode_word(uint(kIq1sGrid[idx]), dl, delt, wa, wb);
}

/* TQ1_0: qs[48] (base-3: 32B*5 + 16B*5) | qh[4] (4B*4) | half d */
template <>
inline void ggml_lane_decode8<GGML_TQ1_0>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const uchar kPow3[5] = {1u, 3u, 9u, 27u, 81u};
	const float d = float(*(device const half *)(blk + 52u));
	if (s < 30u) {
		uint n = 0u, m0 = 0u;
		if (s < 20u) {
			n  = s >> 2;
			m0 = (s & 3u) * 8u;
		} else {
			const uint sr = s - 20u;
			n  = sr >> 1;
			m0 = 32u + (sr & 1u) * 8u;
		}
		const uint p3 = uint(kPow3[n]);
		float v[8];
		#pragma unroll
		for (uint j = 0u; j < 8u; j++) {
			const uint q = (uint(blk[m0 + j]) * p3) & 0xFFu;
			v[j] = float(int((q * 3u) >> 8) - 1) * d;
		}
		wa = float4(v[0], v[1], v[2], v[3]);
		wb = float4(v[4], v[5], v[6], v[7]);
	} else {
		const uint n0 = (s == 30u) ? 0u : 2u;
		const uint pa = uint(kPow3[n0]);
		const uint pb = uint(kPow3[n0 + 1u]);
		float a[4], b[4];
		#pragma unroll
		for (uint j = 0u; j < 4u; j++) {
			const uint qh = uint(blk[48u + j]);
			a[j] = float(int((((qh * pa) & 0xFFu) * 3u) >> 8) - 1) * d;
			b[j] = float(int((((qh * pb) & 0xFFu) * 3u) >> 8) - 1) * d;
		}
		wa = float4(a[0], a[1], a[2], a[3]);
		wb = float4(b[0], b[1], b[2], b[3]);
	}
}

/* TQ2_0: qs[64] (2 groups of 32B, 4x2-bit ternary passes per group) | half d */
template <>
inline void ggml_lane_decode8<GGML_TQ2_0>(device const uchar *blk, uint s, thread float4 &wa, thread float4 &wb)
{
	const float d     = float(*(device const half *)(blk + 64u));
	const uint j_grp  = (s >> 4) * 32u;
	const uint shift  = ((s >> 2) & 3u) * 2u;
	const uint m0     = (s & 3u) * 8u;
	float v[8];
	#pragma unroll
	for (uint i = 0u; i < 8u; i++) {
		const uint q = (uint(blk[j_grp + m0 + i]) >> shift) & 3u;
		v[i] = float(int(q) - 1) * d;
	}
	wa = float4(v[0], v[1], v[2], v[3]);
	wb = float4(v[4], v[5], v[6], v[7]);
}

/* 16-element tile-loader step (elements [(k0 & 255) + 16h, +16) of the super-block): two adjacent slices. */
template <uint QTYPE, uint BLK_BYTES>
inline void ggml_decode16_super(device const uchar *wr, uint k0, uint h, thread float (&v)[16])
{
	device const uchar *blk = wr + ulong(k0 >> 8) * ulong(BLK_BYTES);
	const uint s = ((k0 & 255u) >> 3) + h * 2u;
	float4 a, b, c, d;
	ggml_lane_decode8<QTYPE>(blk, s, a, b);
	ggml_lane_decode8<QTYPE>(blk, s + 1u, c, d);
	v[0]  = a.x; v[1]  = a.y; v[2]  = a.z; v[3]  = a.w;
	v[4]  = b.x; v[5]  = b.y; v[6]  = b.z; v[7]  = b.w;
	v[8]  = c.x; v[9]  = c.y; v[10] = c.z; v[11] = c.w;
	v[12] = d.x; v[13] = d.y; v[14] = d.z; v[15] = d.w;
}

template <>
inline void ggml_decode16<GGML_Q2_K>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_Q2_K, 84u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_Q3_K>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_Q3_K, 110u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_IQ3_XXS>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_IQ3_XXS, 98u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_IQ3_S>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_IQ3_S, 110u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_IQ4_XS>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_IQ4_XS, 136u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_IQ2_XXS>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_IQ2_XXS, 66u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_IQ2_XS>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_IQ2_XS, 74u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_IQ1_S>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_IQ1_S, 50u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_IQ2_S>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_IQ2_S, 82u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_IQ1_M>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_IQ1_M, 56u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_TQ1_0>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_TQ1_0, 54u>(wr, k0, h, v);
}

template <>
inline void ggml_decode16<GGML_TQ2_0>(device const uchar *wr, uint k0, uint h, uint, thread float (&v)[16])
{
	ggml_decode16_super<GGML_TQ2_0, 66u>(wr, k0, h, v);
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
inline float dot_quant_row_simd<GGML_Q4_1>(device const float *x,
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
		device const uchar *blk = wr + ulong(b) * 20ul;
		const half2 dm = *(device const half2 *)blk;
		const float d  = float(dm.x);
		const float m  = float(dm.y);
		const ushort q16 = *(device const ushort *)(blk + 4u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bq = xlo.x * float(q0 & 0x0Fu) +
				 xlo.y * float(q1 & 0x0Fu) +
				 xhi.x * float(q0 >> 4) +
				 xhi.y * float(q1 >> 4);
		const float bx = (xlo.x + xlo.y) + (xhi.x + xhi.y);
		sum = fma(d, bq, fma(m, bx, sum));
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 20ul;
			const half2 dm = *(device const half2 *)blk;
			const float d  = float(dm.x);
			const float m  = float(dm.y);
			const uchar q = blk[4u + lane];
			device const float *xb = x + ulong(b) * 32ul;
			const float x0 = xb[lane];
			const float x1 = xb[16u + lane];
			const float bq = x0 * float(q & 0x0Fu) + x1 * float(q >> 4);
			sum = fma(d, bq, fma(m, x0 + x1, sum));
		}
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_MXFP4>(device const float *x,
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
		device const uchar *blk = wr + ulong(b) * 17ul;
		const float d  = ggml_e8m0_to_fp32_half(uint(blk[0]));
		const uchar q0 = blk[1u + l2];
		const uchar q1 = blk[2u + l2];
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bsum = xlo.x * float(int(kvalues_nvfp4[q0 & 0x0Fu])) +
				   xlo.y * float(int(kvalues_nvfp4[q1 & 0x0Fu])) +
				   xhi.x * float(int(kvalues_nvfp4[q0 >> 4])) +
				   xhi.y * float(int(kvalues_nvfp4[q1 >> 4]));
		sum = fma(d, bsum, sum);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 17ul;
			const float d = ggml_e8m0_to_fp32_half(uint(blk[0]));
			const uchar q = blk[1u + lane];
			device const float *xb = x + ulong(b) * 32ul;
			const float bsum = xb[lane] * float(int(kvalues_nvfp4[q & 0x0Fu])) +
					   xb[16u + lane] * float(int(kvalues_nvfp4[q >> 4]));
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

/*
 * Low-bit super-blocks (Q2_K, Q3_K, IQ3_XXS, IQ3_S, IQ4_XS): lane L decodes elements [8L, 8L + 8)
 * of every 256-element block of the row (ggml_lane_decode8) and dots them with x[8L, 8L + 8).
 */
template <uint QTYPE, uint BLK_BYTES>
inline float ggml_dot_super(device const float *x,
			    device const uchar *wr,
			    uint K,
			    uint lane)
{
	const uint nb = K >> 8;
	float sum = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		float4 wa, wb;
		ggml_lane_decode8<QTYPE>(wr + ulong(b) * ulong(BLK_BYTES), lane, wa, wb);
		device const float *xb = x + ulong(b) * 256ul + lane * 8u;
		sum += dot(*(device const float4 *)xb, wa) + dot(*(device const float4 *)(xb + 4u), wb);
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q2_K>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	return ggml_dot_super<GGML_Q2_K, 84u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_Q3_K>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	return ggml_dot_super<GGML_Q3_K, 110u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ3_XXS>(device const float *x,
					      device const uchar *wr,
					      uint K,
					      uint lane)
{
	return ggml_dot_super<GGML_IQ3_XXS, 98u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ3_S>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_IQ3_S, 110u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ4_XS>(device const float *x,
					     device const uchar *wr,
					     uint K,
					     uint lane)
{
	return ggml_dot_super<GGML_IQ4_XS, 136u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ2_XXS>(device const float *x,
					      device const uchar *wr,
					      uint K,
					      uint lane)
{
	return ggml_dot_super<GGML_IQ2_XXS, 66u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ2_XS>(device const float *x,
					     device const uchar *wr,
					     uint K,
					     uint lane)
{
	return ggml_dot_super<GGML_IQ2_XS, 74u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ1_S>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_IQ1_S, 50u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ2_S>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_IQ2_S, 82u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_IQ1_M>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_IQ1_M, 56u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_TQ1_0>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_TQ1_0, 54u>(x, wr, K, lane);
}

template <>
inline float dot_quant_row_simd<GGML_TQ2_0>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	return ggml_dot_super<GGML_TQ2_0, 66u>(x, wr, K, lane);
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
	case GGML_Q4_1:        return dot_quant_row_simd<GGML_Q4_1>(x, wr, K, lane);
	case GGML_Q5_0:        return dot_quant_row_simd<GGML_Q5_0>(x, wr, K, lane);
	case GGML_Q5_1:        return dot_quant_row_simd<GGML_Q5_1>(x, wr, K, lane);
	case GGML_Q8_0:        return dot_quant_row_simd<GGML_Q8_0>(x, wr, K, lane);
	case GGML_Q4_K:        return dot_quant_row_simd<GGML_Q4_K>(x, wr, K, lane);
	case GGML_Q5_K:        return dot_quant_row_simd<GGML_Q5_K>(x, wr, K, lane);
	case GGML_Q6_K:        return dot_quant_row_simd<GGML_Q6_K>(x, wr, K, lane);
	case GGML_IQ4_NL:      return dot_quant_row_simd<GGML_IQ4_NL>(x, wr, K, lane);
	case GGML_MXFP4:       return dot_quant_row_simd<GGML_MXFP4>(x, wr, K, lane);
	case GGML_NVFP4:       return dot_quant_row_simd<GGML_NVFP4>(x, wr, K, lane);
	case GGML_Q2_K:        return dot_quant_row_simd<GGML_Q2_K>(x, wr, K, lane);
	case GGML_Q3_K:        return dot_quant_row_simd<GGML_Q3_K>(x, wr, K, lane);
	case GGML_IQ2_XXS:     return dot_quant_row_simd<GGML_IQ2_XXS>(x, wr, K, lane);
	case GGML_IQ2_XS:      return dot_quant_row_simd<GGML_IQ2_XS>(x, wr, K, lane);
	case GGML_IQ3_XXS:     return dot_quant_row_simd<GGML_IQ3_XXS>(x, wr, K, lane);
	case GGML_IQ1_S:       return dot_quant_row_simd<GGML_IQ1_S>(x, wr, K, lane);
	case GGML_IQ3_S:       return dot_quant_row_simd<GGML_IQ3_S>(x, wr, K, lane);
	case GGML_IQ2_S:       return dot_quant_row_simd<GGML_IQ2_S>(x, wr, K, lane);
	case GGML_IQ4_XS:      return dot_quant_row_simd<GGML_IQ4_XS>(x, wr, K, lane);
	case GGML_IQ1_M:       return dot_quant_row_simd<GGML_IQ1_M>(x, wr, K, lane);
	case GGML_TQ1_0:       return dot_quant_row_simd<GGML_TQ1_0>(x, wr, K, lane);
	case GGML_TQ2_0:       return dot_quant_row_simd<GGML_TQ2_0>(x, wr, K, lane);
	default:               return 0.0f;
	}
}


/* Low-bit super-blocks: one super-block per simdgroup step, lane L writes elements [8L, 8L + 8). */
template <uint QTYPE, uint BLK_BYTES>
inline void ggml_embed_super(device const uchar *row,
			     device float       *dst,
			     uint                d,
			     uint                sg,
			     uint                lane,
			     uint                n_sg)
{
	const uint nb = d >> 8;
	for (uint b = sg; b < nb; b += n_sg) {
		float4 wa, wb;
		ggml_lane_decode8<QTYPE>(row + ulong(b) * ulong(BLK_BYTES), lane, wa, wb);
		device float4 *o = (device float4 *)(dst + ulong(b) * 256ul + lane * 8u);
		o[0] = wa;
		o[1] = wb;
	}
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup: dequantize token_embd rows into FP32 [n_tokens, d_model]  */
/*    Grid: (n_tokens, 1, 1) threadgroups, 256 threads per threadgroup        */
/* -------------------------------------------------------------------------- */

inline void embed_lookup_raw(device const uchar *row,
			     device float       *dst,
			     uint                d,
			     uint                ggml_type,
			     uint                tid,
			     uint                tg_size,
			     uint                sg,
			     uint                lane,
			     uint                n_sg)
{
	switch (ggml_type) {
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
	case GGML_Q4_1: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 20ul;
				const half2 dm = *(device const half2 *)blk;
				const float sc = float(dm.x);
				const float mv = float(dm.y);
				const uchar q = blk[4u + lane];
				dst[b * 32u + lane]       = fma(sc, float(q & 0x0Fu), mv);
				dst[b * 32u + 16u + lane] = fma(sc, float(q >> 4), mv);
			}
		}
		return;
	}
	case GGML_MXFP4: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 17ul;
				const float sc = ggml_e8m0_to_fp32_half(uint(blk[0]));
				const uchar q = blk[1u + lane];
				dst[b * 32u + lane]       = sc * float(int(kvalues_nvfp4[q & 0x0Fu]));
				dst[b * 32u + 16u + lane] = sc * float(int(kvalues_nvfp4[q >> 4]));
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
	case GGML_Q2_K:
		ggml_embed_super<GGML_Q2_K, 84u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_Q3_K:
		ggml_embed_super<GGML_Q3_K, 110u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ3_XXS:
		ggml_embed_super<GGML_IQ3_XXS, 98u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ3_S:
		ggml_embed_super<GGML_IQ3_S, 110u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ4_XS:
		ggml_embed_super<GGML_IQ4_XS, 136u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ2_XXS:
		ggml_embed_super<GGML_IQ2_XXS, 66u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ2_XS:
		ggml_embed_super<GGML_IQ2_XS, 74u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ1_S:
		ggml_embed_super<GGML_IQ1_S, 50u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ2_S:
		ggml_embed_super<GGML_IQ2_S, 82u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ1_M:
		ggml_embed_super<GGML_IQ1_M, 56u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_TQ1_0:
		ggml_embed_super<GGML_TQ1_0, 54u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_TQ2_0:
		ggml_embed_super<GGML_TQ2_0, 66u>(row, dst, d, sg, lane, n_sg);
		return;
	default:
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

kernel void embed_lookup(device const uchar  *emb_w     [[buffer(0)]],
			 device const int    *token_ids [[buffer(1)]],
			 device float        *out       [[buffer(2)]],
			 constant EmbedParams &p        [[buffer(3)]],
			 device const float  *emb_scale [[buffer(4)]],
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

	embed_lookup_raw(row, dst, d, p.ggml_type, tid, tg_size, sg, lane, n_sg);
	if (p.has_scale != 0u) {
		threadgroup_barrier(mem_flags::mem_device);
		const float gs = emb_scale[0];
		for (uint i = tid; i < d; i += tg_size)
			dst[i] *= gs;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. Specialized vectorized GGML quantized matrix multiplication kernels     */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1) TGs, 128 threads (4 simdgrps)*/
/*    - Single-token decode (nt == 1): vectorized float4/half2/uint path      */
/*    - Batched (nt > 1): scalar-register MATMUL_TILE_T = 4 (zero spill!)     */
/* -------------------------------------------------------------------------- */

inline void ggml_matmul_epilogue1(device float          *Y,
				  device const float    *bias,
				  constant MatmulParams &p,
				  uint                   r,
				  uint                   t0,
				  uint                   lane,
				  float                  total,
				  float                  gs)
{
	if (lane == 0u) {
		total *= gs;
		if (p.has_bias != 0u)
			total += bias[r];
		Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
	}
}

inline void ggml_matmul_epilogue4(device float          *Y,
				  device const float    *bias,
				  constant MatmulParams &p,
				  uint                   r,
				  uint                   t0,
				  uint                   nt,
				  uint                   lane,
				  float                  s0,
				  float                  s1,
				  float                  s2,
				  float                  s3,
				  float                  gs)
{
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0) * gs;
	s1 = simd_sum(s1) * gs;
	s2 = simd_sum(s2) * gs;
	s3 = simd_sum(s3) * gs;
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_f32(device const float   *X       [[buffer(0)]],
		       device const uchar   *W       [[buffer(1)]],
		       device const float   *bias    [[buffer(2)]],
		       device float         *Y       [[buffer(3)]],
		       constant MatmulParams &p      [[buffer(4)]],
		       device const float   *w_scale [[buffer(5)]],
		       uint2 tgid                    [[threadgroup_position_in_grid]],
		       uint  sg                      [[simdgroup_index_in_threadgroup]],
		       uint  lane                    [[thread_index_in_simdgroup]],
		       uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_F32>(x0, wru, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_f16(device const float   *X       [[buffer(0)]],
		       device const uchar   *W       [[buffer(1)]],
		       device const float   *bias    [[buffer(2)]],
		       device float         *Y       [[buffer(3)]],
		       constant MatmulParams &p      [[buffer(4)]],
		       device const float   *w_scale [[buffer(5)]],
		       uint2 tgid                    [[threadgroup_position_in_grid]],
		       uint  sg                      [[simdgroup_index_in_threadgroup]],
		       uint  lane                    [[thread_index_in_simdgroup]],
		       uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_F16>(x0, wru, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_bf16(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_BF16>(x0, wru, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q4_0(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q4_0>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q4_1(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q4_1>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
		device const uchar *blk = wr + ulong(b) * 20ul;
		const half2 dm = *(device const half2 *)blk;
		const float d  = float(dm.x);
		const float m  = float(dm.y);
		const ushort q16 = *(device const ushort *)(blk + 4u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const float2 wlo = fma(float2(float(q0 & 0x0Fu), float(q1 & 0x0Fu)), d, m);
		const float2 whi = fma(float2(float(q0 >> 4), float(q1 >> 4)), d, m);
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 20ul;
			const half2 dm = *(device const half2 *)blk;
			const float d  = float(dm.x);
			const float m  = float(dm.y);
			const uchar q = blk[4u + lane];
			const float w0 = fma(d, float(q & 0x0Fu), m);
			const float w1 = fma(d, float(q >> 4), m);
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_mxfp4(device const float   *X       [[buffer(0)]],
			 device const uchar   *W       [[buffer(1)]],
			 device const float   *bias    [[buffer(2)]],
			 device float         *Y       [[buffer(3)]],
			 constant MatmulParams &p      [[buffer(4)]],
			 device const float   *w_scale [[buffer(5)]],
			 uint2 tgid                    [[threadgroup_position_in_grid]],
			 uint  sg                      [[simdgroup_index_in_threadgroup]],
			 uint  lane                    [[thread_index_in_simdgroup]],
			 uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_MXFP4>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
		device const uchar *blk = wr + ulong(b) * 17ul;
		const float d  = ggml_e8m0_to_fp32_half(uint(blk[0]));
		const uchar q0 = blk[1u + l2];
		const uchar q1 = blk[2u + l2];
		const float2 wlo = float2(d * float(int(kvalues_nvfp4[q0 & 0x0Fu])),
					  d * float(int(kvalues_nvfp4[q1 & 0x0Fu])));
		const float2 whi = float2(d * float(int(kvalues_nvfp4[q0 >> 4])),
					  d * float(int(kvalues_nvfp4[q1 >> 4])));
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 17ul;
			const float d = ggml_e8m0_to_fp32_half(uint(blk[0]));
			const uchar q = blk[1u + lane];
			const float w0 = d * float(int(kvalues_nvfp4[q & 0x0Fu]));
			const float w1 = d * float(int(kvalues_nvfp4[q >> 4]));
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_iq4_nl(device const float   *X       [[buffer(0)]],
			  device const uchar   *W       [[buffer(1)]],
			  device const float   *bias    [[buffer(2)]],
			  device float         *Y       [[buffer(3)]],
			  constant MatmulParams &p      [[buffer(4)]],
			  device const float   *w_scale [[buffer(5)]],
			  uint2 tgid                    [[threadgroup_position_in_grid]],
			  uint  sg                      [[simdgroup_index_in_threadgroup]],
			  uint  lane                    [[thread_index_in_simdgroup]],
			  uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_IQ4_NL>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q5_0(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);
	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q5_0>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q5_1(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q5_1>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q8_0(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q8_0>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q4_k(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q4_K>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q5_k(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q5_K>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q6_k(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q6_K>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_nvfp4(device const float   *X       [[buffer(0)]],
			 device const uchar   *W       [[buffer(1)]],
			 device const float   *bias    [[buffer(2)]],
			 device float         *Y       [[buffer(3)]],
			 constant MatmulParams &p      [[buffer(4)]],
			 device const float   *w_scale [[buffer(5)]],
			 uint2 tgid                    [[threadgroup_position_in_grid]],
			 uint  sg                      [[simdgroup_index_in_threadgroup]],
			 uint  lane                    [[thread_index_in_simdgroup]],
			 uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_NVFP4>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

/*
 * Low-bit 256-element super-block scalar matmul, one output row per simdgroup: a single
 * token takes the GEMV dot product; up to MATMUL_TILE_T tokens share every decoded slice.
 */
template <uint QTYPE, uint BLK_BYTES>
inline void matmul_ggml_super_impl(device const float   *X,
				   device const uchar   *W,
				   device const float   *bias,
				   device float         *Y,
				   constant MatmulParams &p,
				   device const float   *w_scale,
				   uint2                 tgid,
				   uint                  sg,
				   uint                  lane,
				   uint                  n_sg)
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<QTYPE>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb = p.K >> 8;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		float4 wa, wb;
		ggml_lane_decode8<QTYPE>(wr + ulong(b) * ulong(BLK_BYTES), lane, wa, wb);
		const ulong idx = ulong(b) * 256ul + lane * 8u;
		s0 += dot(*(device const float4 *)(x0 + idx), wa) + dot(*(device const float4 *)(x0 + idx + 4ul), wb);
		s1 += dot(*(device const float4 *)(x1 + idx), wa) + dot(*(device const float4 *)(x1 + idx + 4ul), wb);
		s2 += dot(*(device const float4 *)(x2 + idx), wa) + dot(*(device const float4 *)(x2 + idx + 4ul), wb);
		s3 += dot(*(device const float4 *)(x3 + idx), wa) + dot(*(device const float4 *)(x3 + idx + 4ul), wb);
	}
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

#define DEFINE_MATMUL_GGML_SUPER_KERNEL(NAME, QTYPE, BLK_BYTES)                                  \
kernel void NAME(device const float   *X       [[buffer(0)]],                                    \
		 device const uchar   *W       [[buffer(1)]],                                    \
		 device const float   *bias    [[buffer(2)]],                                    \
		 device float         *Y       [[buffer(3)]],                                    \
		 constant MatmulParams &p      [[buffer(4)]],                                    \
		 device const float   *w_scale [[buffer(5)]],                                    \
		 uint2 tgid                    [[threadgroup_position_in_grid]],                \
		 uint  sg                      [[simdgroup_index_in_threadgroup]],              \
		 uint  lane                    [[thread_index_in_simdgroup]],                   \
		 uint  n_sg                    [[simdgroups_per_threadgroup]])                  \
{                                                                                                \
	matmul_ggml_super_impl<QTYPE, BLK_BYTES>(X, W, bias, Y, p, w_scale, tgid, sg, lane, n_sg); \
}

DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_q2_k,    GGML_Q2_K,    84u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_q3_k,    GGML_Q3_K,    110u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq3_xxs, GGML_IQ3_XXS, 98u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq3_s,   GGML_IQ3_S,   110u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq4_xs,  GGML_IQ4_XS,  136u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq2_xxs, GGML_IQ2_XXS, 66u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq2_xs,  GGML_IQ2_XS,  74u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq1_s,   GGML_IQ1_S,   50u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq2_s,   GGML_IQ2_S,   82u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq1_m,   GGML_IQ1_M,   56u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_tq1_0,   GGML_TQ1_0,   54u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_tq2_0,   GGML_TQ2_0,   66u)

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
				    device const float       *g_scale    ,
				    device const float       *u_scale    ,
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
	const float gs = (p.g_has_scale != 0u) ? g_scale[le * p.g_scale_stride_elems] : 1.0f;
	const float us = (p.u_has_scale != 0u) ? u_scale[le * p.u_scale_stride_elems] : 1.0f;

	const float g = dot_quant_row_simd<QTYPE>(xt, grow, p.d_model, lane) * gs;
	const float u = dot_quant_row_simd<QTYPE>(xt, urow, p.d_model, lane) * us;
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
		 device const float       *g_scale    [[buffer(6)]],               \
		 device const float       *u_scale    [[buffer(7)]],               \
		 uint2 tgid                           [[threadgroup_position_in_grid]], \
		 uint  sg                             [[simdgroup_index_in_threadgroup]], \
		 uint  lane                           [[thread_index_in_simdgroup]], \
		 uint  n_sg                           [[simdgroups_per_threadgroup]]) \
{                                                                                  \
	moe_gate_up_swiglu_impl<QTYPE>(X, gate_w, up_w, expert_ids, moe_act, p,    \
				       g_scale, u_scale, tgid, sg, lane, n_sg);    \
}

DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_f32,     GGML_F32)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_f16,     GGML_F16)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_bf16,    GGML_BF16)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q4_0,    GGML_Q4_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q4_1,    GGML_Q4_1)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_0,    GGML_Q5_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_1,    GGML_Q5_1)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q8_0,    GGML_Q8_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q4_k,    GGML_Q4_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_k,    GGML_Q5_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q6_k,    GGML_Q6_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq4_nl,  GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_mxfp4,   GGML_MXFP4)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_nvfp4,   GGML_NVFP4)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q2_k,    GGML_Q2_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q3_k,    GGML_Q3_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq2_xxs, GGML_IQ2_XXS)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq2_xs,  GGML_IQ2_XS)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq1_s,   GGML_IQ1_S)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq2_s,   GGML_IQ2_S)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq4_xs,  GGML_IQ4_XS)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq1_m,   GGML_IQ1_M)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_tq1_0,   GGML_TQ1_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_tq2_0,   GGML_TQ2_0)

/* Fallback when gate_exps and up_exps have different quant types */
kernel void moe_gate_up_swiglu_generic(device const float       *X          [[buffer(0)]],
				       device const uchar       *gate_w     [[buffer(1)]],
				       device const uchar       *up_w       [[buffer(2)]],
				       device const int         *expert_ids [[buffer(3)]],
				       device float             *moe_act    [[buffer(4)]],
				       constant MoeGateUpParams &p          [[buffer(5)]],
				       device const float       *g_scale    [[buffer(6)]],
				       device const float       *u_scale    [[buffer(7)]],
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
	const float gs = (p.g_has_scale != 0u) ? g_scale[le * p.g_scale_stride_elems] : 1.0f;
	const float us = (p.u_has_scale != 0u) ? u_scale[le * p.u_scale_stride_elems] : 1.0f;

	const float g = dot_quant_row_any(p.gate_type, xt, grow, p.d_model, lane) * gs;
	const float u = dot_quant_row_any(p.up_type,   xt, urow, p.d_model, lane) * us;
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
				  device const float          *w_scale    ,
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

	const float ws = (p.has_w_scale != 0u) ? w_scale[le * p.w_scale_stride_elems] : 1.0f;
	const float es = gu_scale[eid] * ws;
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
		 device const float           *w_scale    [[buffer(6)]],               \
		 uint2 tgid                               [[threadgroup_position_in_grid]], \
		 uint  sg                                 [[simdgroup_index_in_threadgroup]], \
		 uint  lane                               [[thread_index_in_simdgroup]], \
		 uint  n_sg                               [[simdgroups_per_threadgroup]]) \
{                                                                                       \
	moe_gate_up_situ_impl<QTYPE>(X, gate_up_w, gu_scale, expert_ids, moe_act, p,    \
				     w_scale, tgid, sg, lane, n_sg);                    \
}

DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_f32,     GGML_F32)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_f16,     GGML_F16)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_bf16,    GGML_BF16)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q4_0,    GGML_Q4_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q4_1,    GGML_Q4_1)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q5_0,    GGML_Q5_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q5_1,    GGML_Q5_1)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q8_0,    GGML_Q8_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q4_k,    GGML_Q4_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q5_k,    GGML_Q5_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q6_k,    GGML_Q6_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq4_nl,  GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_mxfp4,   GGML_MXFP4)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_nvfp4,   GGML_NVFP4)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q2_k,    GGML_Q2_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q3_k,    GGML_Q3_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq2_xxs, GGML_IQ2_XXS)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq2_xs,  GGML_IQ2_XS)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq1_s,   GGML_IQ1_S)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq2_s,   GGML_IQ2_S)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq4_xs,  GGML_IQ4_XS)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq1_m,   GGML_IQ1_M)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_tq1_0,   GGML_TQ1_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_tq2_0,   GGML_TQ2_0)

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
					  device const float     *down_scale     ,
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
		const float ds = (p.has_scale != 0u) ? down_scale[le * p.scale_stride_elems] : 1.0f;
		const float dv = dot_quant_row_simd<QTYPE>(act, drow, p.d_ff_exp, lane) * ds;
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
		 device const float     *down_scale     [[buffer(6)]],                \
		 uint2 tgid                             [[threadgroup_position_in_grid]], \
		 uint  sg                               [[simdgroup_index_in_threadgroup]], \
		 uint  lane                             [[thread_index_in_simdgroup]], \
		 uint  n_sg                             [[simdgroups_per_threadgroup]]) \
{                                                                                     \
	moe_down_weighted_reduce_impl<QTYPE>(moe_act, down_w, expert_ids,             \
					     expert_weights, out, p, down_scale,      \
					     tgid, sg, lane, n_sg);                   \
}

DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_f32,     GGML_F32)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_f16,     GGML_F16)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_bf16,    GGML_BF16)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q4_0,    GGML_Q4_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q4_1,    GGML_Q4_1)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_0,    GGML_Q5_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_1,    GGML_Q5_1)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q8_0,    GGML_Q8_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q4_k,    GGML_Q4_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_k,    GGML_Q5_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q6_k,    GGML_Q6_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq4_nl,  GGML_IQ4_NL)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_mxfp4,   GGML_MXFP4)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_nvfp4,   GGML_NVFP4)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q2_k,    GGML_Q2_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q3_k,    GGML_Q3_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq2_xxs, GGML_IQ2_XXS)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq2_xs,  GGML_IQ2_XS)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq1_s,   GGML_IQ1_S)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq2_s,   GGML_IQ2_S)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq4_xs,  GGML_IQ4_XS)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq1_m,   GGML_IQ1_M)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_tq1_0,   GGML_TQ1_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_tq2_0,   GGML_TQ2_0)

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
				 device const float   *w_scale,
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
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;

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
				 sg_m, sg_n, tid, gs);
}

#define DEFINE_MATMUL_GGML_MMA_KERNEL(NAME, QTYPE, T_MMA)                                    \
kernel void NAME(device const float    *X       [[buffer(0)]],                               \
		 device const uchar    *W       [[buffer(1)]],                               \
		 device const float    *bias    [[buffer(2)]],                               \
		 device float          *Y       [[buffer(3)]],                               \
		 constant MatmulParams &p       [[buffer(4)]],                               \
		 device const float    *w_scale [[buffer(5)]],                               \
		 uint2 tgid                     [[threadgroup_position_in_grid]],            \
		 uint  tid                      [[thread_index_in_threadgroup]],             \
		 uint  sg                       [[simdgroup_index_in_threadgroup]])          \
{                                                                                            \
	threadgroup float sh_mem[MMA_SMEM_FLOATS];                                           \
	matmul_ggml_mma_impl<QTYPE, T_MMA>(X, W, bias, Y, p, w_scale, sh_mem, tgid, tid, sg); \
}

DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_f32_mma,     GGML_F32,     half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_f16_mma,     GGML_F16,     half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_bf16_mma,    GGML_BF16,    bfloat)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q4_0_mma,    GGML_Q4_0,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q4_1_mma,    GGML_Q4_1,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q5_0_mma,    GGML_Q5_0,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q5_1_mma,    GGML_Q5_1,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q8_0_mma,    GGML_Q8_0,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q4_k_mma,    GGML_Q4_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q5_k_mma,    GGML_Q5_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q6_k_mma,    GGML_Q6_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq4_nl_mma,  GGML_IQ4_NL,  half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_mxfp4_mma,   GGML_MXFP4,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_nvfp4_mma,   GGML_NVFP4,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q2_k_mma,    GGML_Q2_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q3_k_mma,    GGML_Q3_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq2_xxs_mma, GGML_IQ2_XXS, half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq2_xs_mma,  GGML_IQ2_XS,  half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq3_xxs_mma, GGML_IQ3_XXS, half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq1_s_mma,   GGML_IQ1_S,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq3_s_mma,   GGML_IQ3_S,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq2_s_mma,   GGML_IQ2_S,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq4_xs_mma,  GGML_IQ4_XS,  half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq1_m_mma,   GGML_IQ1_M,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_tq1_0_mma,   GGML_TQ1_0,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_tq2_0_mma,   GGML_TQ2_0,   half)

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
inline void moe_grouped_gate_up_ggml_mma_impl(device const float                 *sorted_x,
					      device const uchar                 *gate_w,
					      device const uchar                 *up_w,
					      device const MetalMoeTileDesc      *tile_map,
					      device float                       *sorted_act,
					      constant MetalMoeGroupedGgmlParams &p,
					      device const float                 *g_scale,
					      device const float                 *u_scale,
					      threadgroup float                  *sh_mem,
					      uint2                               tgid,
					      uint                                tid,
					      uint                                sg)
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
	const float gs = (p.g_has_scale != 0u) ? g_scale[td.local_exp * p.g_scale_stride_elems] : 1.0f;
	const float us = (p.u_has_scale != 0u) ? u_scale[td.local_exp * p.u_scale_stride_elems] : 1.0f;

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
					acc_g, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid,
					gs, us);
}

template <uint QTYPE, typename T_MMA>
inline void moe_grouped_down_ggml_mma_impl(device const float                 *sorted_act,
					   device const uchar                 *down_w,
					   device const MetalMoeTileDesc      *tile_map,
					   device float                       *sorted_out,
					   constant MetalMoeGroupedGgmlParams &p,
					   device const float                 *down_scale,
					   threadgroup float                  *sh_C,
					   uint2                               tgid,
					   uint                                tid,
					   uint                                sg)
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
	const float ds = (p.g_has_scale != 0u) ? down_scale[td.local_exp * p.g_scale_stride_elems] : 1.0f;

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
				 acc, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid, ds);
}

#define DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(SUFFIX, QTYPE, T_MMA)                                    \
kernel void moe_grouped_gate_up_swiglu_##SUFFIX##_mma(                                              \
		device const float                 *sorted_x   [[buffer(0)]],                       \
		device const uchar                 *gate_w     [[buffer(1)]],                       \
		device const uchar                 *up_w       [[buffer(2)]],                       \
		device const MetalMoeTileDesc      *tile_map   [[buffer(3)]],                       \
		device float                       *sorted_act [[buffer(4)]],                       \
		constant MetalMoeGroupedGgmlParams &p          [[buffer(5)]],                       \
		device const float                 *g_scale    [[buffer(6)]],                       \
		device const float                 *u_scale    [[buffer(7)]],                       \
		uint2 tgid                                      [[threadgroup_position_in_grid]],   \
		uint  tid                                       [[thread_index_in_threadgroup]],    \
		uint  sg                                        [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_GATE_UP_FLOATS];                                           \
	moe_grouped_gate_up_ggml_mma_impl<QTYPE, T_MMA>(sorted_x, gate_w, up_w, tile_map,            \
							sorted_act, p, g_scale, u_scale,             \
							sh_mem, tgid, tid, sg);                      \
}                                                                                                    \
kernel void moe_grouped_down_##SUFFIX##_mma(                                                        \
		device const float                 *sorted_act [[buffer(0)]],                       \
		device const uchar                 *down_w     [[buffer(1)]],                       \
		device const MetalMoeTileDesc      *tile_map   [[buffer(2)]],                       \
		device float                       *sorted_out [[buffer(3)]],                       \
		constant MetalMoeGroupedGgmlParams &p          [[buffer(4)]],                       \
		device const float                 *down_scale [[buffer(5)]],                       \
		uint2 tgid                                      [[threadgroup_position_in_grid]],   \
		uint  tid                                       [[thread_index_in_threadgroup]],    \
		uint  sg                                        [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_FLOATS];                                                   \
	moe_grouped_down_ggml_mma_impl<QTYPE, T_MMA>(sorted_act, down_w, tile_map, sorted_out,       \
						     p, down_scale, sh_mem, tgid, tid, sg);          \
}

DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(f32,     GGML_F32,     half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(f16,     GGML_F16,     half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(bf16,    GGML_BF16,    bfloat)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q4_0,    GGML_Q4_0,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q4_1,    GGML_Q4_1,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q5_0,    GGML_Q5_0,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q5_1,    GGML_Q5_1,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q8_0,    GGML_Q8_0,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q4_k,    GGML_Q4_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q5_k,    GGML_Q5_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q6_k,    GGML_Q6_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq4_nl,  GGML_IQ4_NL,  half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(mxfp4,   GGML_MXFP4,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(nvfp4,   GGML_NVFP4,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q2_k,    GGML_Q2_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q3_k,    GGML_Q3_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq2_xxs, GGML_IQ2_XXS, half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq2_xs,  GGML_IQ2_XS,  half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq3_xxs, GGML_IQ3_XXS, half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq1_s,   GGML_IQ1_S,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq3_s,   GGML_IQ3_S,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq2_s,   GGML_IQ2_S,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq4_xs,  GGML_IQ4_XS,  half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq1_m,   GGML_IQ1_M,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(tq1_0,   GGML_TQ1_0,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(tq2_0,   GGML_TQ2_0,   half)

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
						   device const float                     *w_scale,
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
	const float ws = (p.has_w_scale != 0u) ? w_scale[td.local_exp * p.w_scale_stride_elems] : 1.0f;
	const float es = gu_scale[p.exp_start + td.local_exp] * ws;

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
		device const float                     *w_scale    [[buffer(6)]],                   \
		uint2 tgid                                         [[threadgroup_position_in_grid]],\
		uint  tid                                          [[thread_index_in_threadgroup]], \
		uint  sg                                           [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_GATE_UP_FLOATS];                                           \
	moe_grouped_gate_up_situ_ggml_mma_impl<QTYPE, T_MMA>(sorted_x, gate_up_w, gu_scale,          \
							     tile_map, sorted_act, p, w_scale,       \
							     sh_mem, tgid, tid, sg);                 \
}

DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(f32,     GGML_F32,     half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(f16,     GGML_F16,     half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(bf16,    GGML_BF16,    bfloat)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q4_0,    GGML_Q4_0,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q4_1,    GGML_Q4_1,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q5_0,    GGML_Q5_0,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q5_1,    GGML_Q5_1,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q8_0,    GGML_Q8_0,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q4_k,    GGML_Q4_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q5_k,    GGML_Q5_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q6_k,    GGML_Q6_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq4_nl,  GGML_IQ4_NL,  half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(mxfp4,   GGML_MXFP4,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(nvfp4,   GGML_NVFP4,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q2_k,    GGML_Q2_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q3_k,    GGML_Q3_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq2_xxs, GGML_IQ2_XXS, half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq2_xs,  GGML_IQ2_XS,  half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq3_xxs, GGML_IQ3_XXS, half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq1_s,   GGML_IQ1_S,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq3_s,   GGML_IQ3_S,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq2_s,   GGML_IQ2_S,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq4_xs,  GGML_IQ4_XS,  half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq1_m,   GGML_IQ1_M,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(tq1_0,   GGML_TQ1_0,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(tq2_0,   GGML_TQ2_0,   half)

/* -------------------------------------------------------------------------- */
/* Sparse-block exact GEMV for HeadScreen exact verification                  */
/*   Grid: (grid_blocks * 32, n_tokens, 1), TG: (128, 1, 1)                   */
/*   128 rows/block split across 32 sub-tiles * 4 simdgroups/TG.              */
/* -------------------------------------------------------------------------- */

kernel void matmul_ggml_blocks(device const float          *X            [[buffer(0)]],
			       device const uchar          *W            [[buffer(1)]],
			       device float                *Y            [[buffer(2)]],
			       device const uchar          *block_flags  [[buffer(3)]],
			       device const uint           *block_ids    [[buffer(4)]],
			       device const uint           *block_counts [[buffer(5)]],
			       device const float          *gs_buf       [[buffer(6)]],
			       constant MatmulBlocksParams &p            [[buffer(7)]],
			       uint2 tgid [[threadgroup_position_in_grid]],
			       uint  sg   [[simdgroup_index_in_threadgroup]],
			       uint  lane [[thread_index_in_simdgroup]])
{
	const uint slot       = tgid.x >> 5;
	const uint sub        = tgid.x & 31u;
	const uint t          = tgid.y;
	const uint row_in_blk = (sub << 2) + sg;
	if (t >= p.n_tokens)
		return;

	uint  blk     = slot;
	ulong out_idx = 0ul;
	if (p.use_ids != 0u) {
		if (slot >= p.max_hot_blocks)
			return;
		out_idx = ulong(t) * ulong(p.y_stride_floats) +
			  ulong(slot) * 128ul + ulong(row_in_blk);
		if (slot >= block_counts[t]) {
			if (lane == 0u)
				Y[out_idx] = -INFINITY;
			return;
		}
		blk = block_ids[ulong(t) * ulong(p.max_hot_blocks) + slot];
	} else {
		if (slot >= p.n_blocks)
			return;
		if (block_flags[ulong(t) * ulong(p.n_blocks) + slot] == 0u)
			return;
		out_idx = ulong(t) * ulong(p.y_stride_floats) +
			  (ulong(blk) << 7) + ulong(row_in_blk);
	}

	const uint r = (blk << 7) + row_in_blk;
	if (r >= p.R) {
		if (p.use_ids != 0u && lane == 0u)
			Y[out_idx] = -INFINITY;
		return;
	}

	device const float *xt  = X + ulong(t) * ulong(p.K);
	device const uchar *wr  = W + ulong(r) * ulong(p.w_row_bytes);
	const float         gs  = (p.flags != 0u) ? gs_buf[0] : 1.0f;
	const float         dot = dot_quant_row_any(p.qtype, xt, wr, p.K, lane) * gs;
	if (lane == 0u)
		Y[out_idx] = dot;
}
#endif /* CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_GGML_METAL */
