/*
 * Cinder: kernels/metal/quant/ggml_decode_blocks.metal
 *
 * GGML basic & K-quant (Q4_K/Q5_K/Q6_K) 16-element tile decoders (Metal 3.1 + Metal 4).
 */
#ifndef CINDER_ENGINE_GGML_DECODE_BLOCKS_METAL
#define CINDER_ENGINE_GGML_DECODE_BLOCKS_METAL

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

#endif /* CINDER_ENGINE_GGML_DECODE_BLOCKS_METAL */
