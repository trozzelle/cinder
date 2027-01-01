/*
 * Cinder: kernels/metal/quant/fitq_decode_swar.metal
 *
 * The FITQ decode is derived from the FITQ FORMAT.md section 6.6 reference decoder, Copyright 2026 Morrowmake,
 * Apache-2.0; modified (re-expressed as Metal kernels). See THIRD_PARTY_LICENSES.md section 4.
 *
 * Normative 7-code SWAR FITQ v1.0 trellis/ring decoders & MoE expert slice
 * resolvers (shared by Metal 3.1 and Metal 4 companion modules).
 */
#ifndef CINDER_ENGINE_FITQ_DECODE_SWAR_METAL
#define CINDER_ENGINE_FITQ_DECODE_SWAR_METAL

constant uint FITQ_KIND_PACKED    = 0u;
constant uint FITQ_KIND_PLAIN8    = 1u;
constant uint FITQ_KIND_INT8ROW   = 2u;
constant uint FITQ_KIND_PACKEDROW = 3u;

constant uint FITQ_CODE_T2        = 1u;
constant uint FITQ_CODE_T2P5      = 2u;
constant uint FITQ_CODE_T3        = 3u;
constant uint FITQ_CODE_T3P5      = 4u;
constant uint FITQ_CODE_T4        = 5u;
constant uint FITQ_CODE_T5        = 6u;
constant uint FITQ_CODE_T6        = 7u;

constant uint FITQ_FLAG_MIXED_EXP = 1u << 15;

constant uint FITQ_SYAV_K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constant uint FITQ_K0[4]     = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint FITQ_K1[4]     = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

/* 16-byte inline header at plane0 + local_exp * stride when FITQ_FLAG_MIXED_EXP is set. */
struct FitqDeviceExpertMeta {
	uint flags;
	uint unit_f32_bits;
	uint payload_bytes;
	uint w_words;
};

inline float fitq_centre_f32(uint code)
{
	switch (code) {
	case FITQ_CODE_T2:
	case FITQ_CODE_T2P5:
	case FITQ_CODE_T3:   return 32347.0f * (1.0f / 256.0f);
	case FITQ_CODE_T3P5: return 5376.0f  * (1.0f / 256.0f);
	case FITQ_CODE_T4:   return 7296.0f  * (1.0f / 256.0f);
	case FITQ_CODE_T5:   return 29312.0f * (1.0f / 256.0f);
	case FITQ_CODE_T6:   return 28800.0f * (1.0f / 256.0f);
	default:             return 0.0f;
	}
}

inline uint fitq_window_tile32(device const uint *w, uint nw, uint e)
{
	const uint B     = nw << 5;
	const uint start = (e >= 32u) ? (e - 32u) : (e + B - 32u);
	const uint wi    = start >> 5;
	const uint bo    = start & 31u;
	const uint a     = w[wi];
	if (bo == 0u)
		return a;
	const uint wn = (wi + 1u == nw) ? 0u : (wi + 1u);
	return (a << bo) | (w[wn] >> (32u - bo));
}

inline uint fitq_window_tile24(device const uint *w, uint nw, uint e)
{
	const uint B     = nw << 5;
	const uint start = (e >= 24u) ? (e - 24u) : (e + B - 24u);
	const uint wi    = start >> 5;
	const uint bo    = start & 31u;
	const uint a     = w[wi];
	if (bo <= 8u)
		return (a >> (8u - bo)) & 0xFFFFFFu;
	const uint wn = (wi + 1u == nw) ? 0u : (wi + 1u);
	return ((a << (bo - 8u)) | (w[wn] >> (40u - bo))) & 0xFFFFFFu;
}

inline uint fitq_fine_word(device const uint *wf, uint t, uint f_bits)
{
	if (f_bits == 2u)
		return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
	if (f_bits == 3u) {
		const uint g = t >> 3;
		const uint s = t & 7u;
		switch (s) {
		case 0u: return wf[3u * g + 0u] & 0x07070707u;
		case 1u: return (wf[3u * g + 0u] >> 3) & 0x07070707u;
		case 2u: return wf[3u * g + 1u] & 0x07070707u;
		case 3u: return (wf[3u * g + 1u] >> 3) & 0x07070707u;
		case 4u: return wf[3u * g + 2u] & 0x07070707u;
		case 5u: return (wf[3u * g + 2u] >> 3) & 0x07070707u;
		case 6u: return ((wf[3u * g + 0u] >> 6) & 0x03030303u) |
				((wf[3u * g + 1u] >> 4) & 0x04040404u);
		default: return ((wf[3u * g + 1u] >> 7) & 0x01010101u) |
				((wf[3u * g + 2u] >> 5) & 0x06060606u);
		}
	}
	const uint u = wf[t >> 1];
	return (t & 1u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
}

inline uint fitq_swar_syav(uint x, uint syav_k)
{
	const uint r1 = x * syav_k;
	const uint y  = r1 & 0x87878787u;
	return (y + (y << 4)) + r1;
}

inline uint fitq_swar_q2_coarse(uint x, uint k0_c)
{
	const uint A = x * k0_c;
	return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

inline uint fitq_swar_q3_coarse(uint x, uint k0_c, uint k1_c)
{
	const uint A = x * k0_c;
	const uint B = x * k1_c;
	return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

struct FitqT5FinePlan {
	uint fi0;
	uint sh0;
	uint m0;
	uint fi1;
	uint sh1;
	uint m1;
	bool two_words;
};

inline FitqT5FinePlan fitq_t5_fine_plan(uint step)
{
	const uint g  = step >> 3;
	const uint s  = step & 7u;
	const uint fb = 16u + 3u * g;
	FitqT5FinePlan p{fb, 0u, 0x07070707u, fb, 0u, 0u, s >= 6u};
	if (s == 1u) {
		p.sh0 = 3u;
	} else if (s == 2u) {
		p.fi0 = fb + 1u;
	} else if (s == 3u) {
		p.fi0 = fb + 1u; p.sh0 = 3u;
	} else if (s == 4u) {
		p.fi0 = fb + 2u;
	} else if (s == 5u) {
		p.fi0 = fb + 2u; p.sh0 = 3u;
	} else if (s == 6u) {
		p.sh0 = 6u; p.m0 = 0x03030303u;
		p.fi1 = fb + 1u; p.sh1 = 4u; p.m1 = 0x04040404u;
	} else if (s == 7u) {
		p.fi0 = fb + 1u; p.sh0 = 7u; p.m0 = 0x01010101u;
		p.fi1 = fb + 2u; p.sh1 = 5u; p.m1 = 0x06060606u;
	}
	return p;
}

inline half4 fitq_dequant_u8x4_half4(uint qw, float sc, float bc)
{
	return half4(half(fma(float(qw & 0xFFu),         sc, bc)),
		     half(fma(float((qw >> 8) & 0xFFu),  sc, bc)),
		     half(fma(float((qw >> 16) & 0xFFu), sc, bc)),
		     half(fma(float((qw >> 24) & 0xFFu), sc, bc)));
}

/* Decode 4 uint8 weights for step t in [0, 64) of one 16x16 FITQ tile (bit-exact to quant_fitq.cpp). */
inline uint fitq_decode_tile_step(device const uint *w, uint code, uint t)
{
	const uint ph = t & 3u;
	if (code <= FITQ_CODE_T3) {
		const uint kS = (code == FITQ_CODE_T2) ? 8u : ((code == FITQ_CODE_T2P5) ? 10u : 12u);
		const uint nw = (code == FITQ_CODE_T2) ? 16u : ((code == FITQ_CODE_T2P5) ? 20u : 24u);
		const uint x  = fitq_window_tile32(w, nw, (t + 1u) * kS);
		return fitq_swar_syav(x, FITQ_SYAV_K[ph]);
	}
	if (code == FITQ_CODE_T3P5) {
		const uint x  = fitq_window_tile24(w, 12u, (t + 1u) * 6u);
		const uint cv = fitq_swar_q2_coarse(x, FITQ_K0[ph]);
		return cv + (fitq_fine_word(w + 12u, t, 2u) << 2);
	}
	const uint x  = fitq_window_tile32(w, 16u, (t + 1u) * 8u);
	const uint cv = fitq_swar_q3_coarse(x, FITQ_K0[ph], FITQ_K1[ph]);
	if (code == FITQ_CODE_T4)
		return cv + (fitq_fine_word(w + 16u, t, 2u) << 2);
	if (code == FITQ_CODE_T5)
		return (cv << 2) + 7u * fitq_fine_word(w + 16u, t, 3u);
	/* FITQ_CODE_T6 */
	return (cv << 2) + 3u * fitq_fine_word(w + 16u, t, 4u);
}

/* General circular bit-window extractor for packedrow short tail rings (32*m values). */
inline uint fitq_ring_bit(device const uint *w, int B, int x)
{
	int m = x % B;
	if (m < 0)
		m += B;
	const uint ux = uint(m);
	return (w[ux >> 5] >> (31u - (ux & 31u))) & 1u;
}

inline uint fitq_ring_window(device const uint *w, int B, int e, uint L)
{
	uint s = 0u;
	for (uint i = 0u; i < L; i++)
		s = (s << 1) | fitq_ring_bit(w, B, e - int(L) + int(i));
	return s;
}

inline uint fitq_decode_ring_step(device const uint *w, uint code, uint nvals, uint t)
{
	const uint n_steps = nvals >> 2;
	const uint ph = t & 3u;
	if (code <= FITQ_CODE_T3) {
		const uint kS = (code == FITQ_CODE_T2) ? 8u : ((code == FITQ_CODE_T2P5) ? 10u : 12u);
		const int  B  = int(n_steps * kS);
		const uint x  = fitq_ring_window(w, B, int((t + 1u) * kS), 32u);
		return fitq_swar_syav(x, FITQ_SYAV_K[ph]);
	}
	const uint kS_c = (code == FITQ_CODE_T3P5) ? 6u : 8u;
	const uint L    = (code == FITQ_CODE_T3P5) ? 24u : 32u;
	const int  B_c  = int(n_steps * kS_c);
	const uint W_c  = (uint(B_c) + 31u) >> 5;
	const uint x    = fitq_ring_window(w, B_c, int((t + 1u) * kS_c), L);
	if (code == FITQ_CODE_T3P5) {
		const uint cv = fitq_swar_q2_coarse(x, FITQ_K0[ph]);
		return cv + (fitq_fine_word(w + W_c, t, 2u) << 2);
	}
	const uint cv = fitq_swar_q3_coarse(x, FITQ_K0[ph], FITQ_K1[ph]);
	if (code == FITQ_CODE_T4)
		return cv + (fitq_fine_word(w + W_c, t, 2u) << 2);
	if (code == FITQ_CODE_T5)
		return (cv << 2) + 7u * fitq_fine_word(w + W_c, t, 3u);
	return (cv << 2) + 3u * fitq_fine_word(w + W_c, t, 4u);
}

/*
 * Shared B-tile loader for Metal 3.1 MMA (LD=36) and Metal 4 MPP (LD=32):
 * Decodes [n_valid <= 64 rows] x [32 K columns] of rotated-basis weights W_tilde
 * into sh_B[r * LD + c] (zero-padded OOB). Supports all 4 FITQ kinds.
 */
/*
 * Compile-time code-specialized 64 x 32 B-tile loader for FITQ_KIND_PACKED (row_first % 16 == 0).
 * Because 128 threads step rr by +16 (4 iterations per thread), lr = rr & 15 and cg = tid & 7 are
 * invariant across all 4 iterations: bit-extraction offsets and SWAR multipliers are hoisted once
 * per thread, dequant uses a single FMA per element, and sh_B writes use 64-bit half4 stores.
 */

struct FitqExpertSlice {
	device const uchar *w;
	uint                kind;
	uint                code;
	uint                rot_out;
	uint                row_bytes;
	uint                w_words;
	float               unit_f32;
};

inline FitqExpertSlice fitq_resolve_expert(device const uchar *W_base,
					   ulong               w_stride,
					   uint                local_exp,
					   uint                base_flags,
					   uint                base_rb,
					   uint                base_w_words,
					   float               base_unit,
					   uint                K)
{
	device const uchar *ebase = W_base + ulong(local_exp) * w_stride;
	if ((base_flags & FITQ_FLAG_MIXED_EXP) != 0u) {
		device const FitqDeviceExpertMeta *em = (device const FitqDeviceExpertMeta *)ebase;
		const uint ef   = em->flags;
		const uint kind = ef & 0x7u;
		const uint ww   = em->w_words;
		return FitqExpertSlice{
			ebase + 16ul,
			kind,
			(ef >> 3) & 0x7u,
			1u << ((ef >> 10) & 0x7u),
			(kind == FITQ_KIND_PACKED) ? ((K >> 4) * ww * 4u) : K,
			ww,
			as_type<float>(em->unit_f32_bits),
		};
	}
	return FitqExpertSlice{
		ebase,
		base_flags & 0x7u,
		(base_flags >> 3) & 0x7u,
		1u << ((base_flags >> 10) & 0x7u),
		base_rb,
		base_w_words,
		base_unit,
	};
}

inline uint fitq_expert_rot_out(device const uchar *W_base,
				ulong               w_stride,
				uint                local_exp,
				uint                base_flags)
{
	if ((base_flags & FITQ_FLAG_MIXED_EXP) != 0u) {
		device const FitqDeviceExpertMeta *em =
			(device const FitqDeviceExpertMeta *)(W_base + ulong(local_exp) * w_stride);
		return 1u << ((em->flags >> 10) & 0x7u);
	}
	return 1u << ((base_flags >> 10) & 0x7u);
}

#endif /* CINDER_ENGINE_FITQ_DECODE_SWAR_METAL */
