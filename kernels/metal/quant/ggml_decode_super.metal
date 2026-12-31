/*
 * Cinder: kernels/metal/quant/ggml_decode_super.metal
 *
 * GGML 256-element low-bit super-block lane & 16-element tile decoders (Metal 3.1 + Metal 4).
 */
#ifndef CINDER_ENGINE_GGML_DECODE_SUPER_METAL
#define CINDER_ENGINE_GGML_DECODE_SUPER_METAL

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

#endif /* CINDER_ENGINE_GGML_DECODE_SUPER_METAL */
