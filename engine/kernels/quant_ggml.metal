/*
 * Cinder: engine/kernels/quant_ggml.metal
 *
 * Pure 1-plane GGML block Metal 4 MSL kernels for 17 GGML types:
 *   F32 (0), F16 (1), Q4_0 (2), Q5_0 (6), Q5_1 (7), Q8_0 (8), Q2_K (10), Q3_K (11),
 *   Q4_K (12), Q5_K (13), Q6_K (14), IQ3_XXS (18), IQ4_NL (20), IQ3_S (21), IQ4_XS (23),
 *   BF16 (30), NVFP4 (40)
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
	case GGML_Q2_K:        return dot_quant_row_simd<GGML_Q2_K>(x, wr, K, lane);
	case GGML_Q3_K:        return dot_quant_row_simd<GGML_Q3_K>(x, wr, K, lane);
	case GGML_IQ3_XXS:     return dot_quant_row_simd<GGML_IQ3_XXS>(x, wr, K, lane);
	case GGML_IQ3_S:       return dot_quant_row_simd<GGML_IQ3_S>(x, wr, K, lane);
	case GGML_IQ4_XS:      return dot_quant_row_simd<GGML_IQ4_XS>(x, wr, K, lane);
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
 * Q2_K / Q3_K / IQ3_XXS / IQ3_S / IQ4_XS scalar matmul, one output row per simdgroup: a single
 * token takes the GEMV dot product; up to MATMUL_TILE_T tokens share every decoded slice.
 */
template <uint QTYPE, uint BLK_BYTES>
inline void matmul_ggml_super_impl(device const float   *X,
				   device const uchar   *W,
				   device const float   *bias,
				   device float         *Y,
				   constant MatmulParams &p,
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
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<QTYPE>(x0, wr, p.K, lane);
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
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

#define DEFINE_MATMUL_GGML_SUPER_KERNEL(NAME, QTYPE, BLK_BYTES)                         \
kernel void NAME(device const float   *X    [[buffer(0)]],                              \
		 device const uchar   *W    [[buffer(1)]],                              \
		 device const float   *bias [[buffer(2)]],                              \
		 device float         *Y    [[buffer(3)]],                              \
		 constant MatmulParams &p   [[buffer(4)]],                              \
		 uint2 tgid                 [[threadgroup_position_in_grid]],           \
		 uint  sg                   [[simdgroup_index_in_threadgroup]],         \
		 uint  lane                 [[thread_index_in_simdgroup]],              \
		 uint  n_sg                 [[simdgroups_per_threadgroup]])             \
{                                                                                       \
	matmul_ggml_super_impl<QTYPE, BLK_BYTES>(X, W, bias, Y, p, tgid, sg, lane, n_sg); \
}

DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_q2_k,    GGML_Q2_K,    84u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_q3_k,    GGML_Q3_K,    110u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq3_xxs, GGML_IQ3_XXS, 98u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq3_s,   GGML_IQ3_S,   110u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq4_xs,  GGML_IQ4_XS,  136u)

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
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q2_k,      GGML_Q2_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q3_k,      GGML_Q3_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq3_xxs,   GGML_IQ3_XXS)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq3_s,     GGML_IQ3_S)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq4_xs,    GGML_IQ4_XS)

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
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q2_k,    GGML_Q2_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q3_k,    GGML_Q3_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq4_xs,  GGML_IQ4_XS)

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
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q2_k,       GGML_Q2_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q3_k,       GGML_Q3_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq3_xxs,    GGML_IQ3_XXS)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq3_s,      GGML_IQ3_S)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq4_xs,     GGML_IQ4_XS)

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
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q2_k_mma,    GGML_Q2_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q3_k_mma,    GGML_Q3_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq3_xxs_mma, GGML_IQ3_XXS, half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq3_s_mma,   GGML_IQ3_S,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq4_xs_mma,  GGML_IQ4_XS,  half)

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
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q2_k,    GGML_Q2_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q3_k,    GGML_Q3_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq3_xxs, GGML_IQ3_XXS, half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq3_s,   GGML_IQ3_S,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq4_xs,  GGML_IQ4_XS,  half)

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
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q2_k,    GGML_Q2_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q3_k,    GGML_Q3_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq3_xxs, GGML_IQ3_XXS, half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq3_s,   GGML_IQ3_S,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq4_xs,  GGML_IQ4_XS,  half)

#endif /* CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_GGML_METAL */
