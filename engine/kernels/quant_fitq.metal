/*
 * Cinder: engine/kernels/quant_fitq.metal
 *
 * Native zero-copy 2-4 plane FITQ v1.0 (WeightFormat::Fitq) Metal kernels:
 *   - Normative 7-code SWAR decoder (t2, t2p5, t3 SyAv; t3p5, t4, t5, t6
 *     split-trellis Q2/Q3) + plain8 + int8row + packedrow.
 *   - Standalone power-of-2 Sylvester Hadamard input rotation (rot_in 1..4096)
 *     and in-threadgroup / epilogue output rotation (rot_out 1..128).
 *   - Metal 3.1 GEMV, 32x64 MMA (metal_mma.metal), embeddings (int8row /
 *     packedrow), and uniform + mixed-code MoE (gate_up SwiGLU & down reduce).
 *   - Shared tile loader exposed under CINDER_METAL4_COMPANION for
 *     metal4_quant_fitq.metal (Metal 4 MPP 64x64 matmul2d).
 */
#ifndef CINDER_ENGINE_QUANT_FITQ_METAL
#define CINDER_ENGINE_QUANT_FITQ_METAL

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

/* Decode 4 uint8 weights for step t in [0, 64) of one 16x16 FITQ tile (bit-exact to quant_fitq.cpp). */
inline uint fitq_decode_tile_step(device const uint *w, uint code, uint t)
{
	const uint ph = t & 3u;
	if (code <= FITQ_CODE_T3) {
		const uint kS = (code == FITQ_CODE_T2) ? 8u : ((code == FITQ_CODE_T2P5) ? 10u : 12u);
		const uint nw = (code == FITQ_CODE_T2) ? 16u : ((code == FITQ_CODE_T2P5) ? 20u : 24u);
		const uint x  = fitq_window_tile32(w, nw, (t + 1u) * kS);
		const uint r1 = x * FITQ_SYAV_K[ph];
		const uint y  = r1 & 0x87878787u;
		return (y + (y << 4)) + r1;
	}
	if (code == FITQ_CODE_T3P5) {
		const uint x  = fitq_window_tile24(w, 12u, (t + 1u) * 6u);
		const uint A  = x * FITQ_K0[ph];
		const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
		const uint fv = fitq_fine_word(w + 12u, t, 2u);
		return cv + (fv << 2);
	}
	const uint x  = fitq_window_tile32(w, 16u, (t + 1u) * 8u);
	const uint A  = x * FITQ_K0[ph];
	const uint B  = x * FITQ_K1[ph];
	const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
	if (code == FITQ_CODE_T4) {
		const uint fv = fitq_fine_word(w + 16u, t, 2u);
		return cv + (fv << 2);
	}
	if (code == FITQ_CODE_T5) {
		const uint fv = fitq_fine_word(w + 16u, t, 3u);
		return (cv << 2) + 7u * fv;
	}
	/* FITQ_CODE_T6 */
	const uint fv = fitq_fine_word(w + 16u, t, 4u);
	return (cv << 2) + 3u * fv;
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
		const uint r1 = x * FITQ_SYAV_K[ph];
		const uint y  = r1 & 0x87878787u;
		return (y + (y << 4)) + r1;
	}
	const uint kS_c = (code == FITQ_CODE_T3P5) ? 6u : 8u;
	const uint L    = (code == FITQ_CODE_T3P5) ? 24u : 32u;
	const int  B_c  = int(n_steps * kS_c);
	const uint W_c  = (uint(B_c) + 31u) >> 5;
	const uint x    = fitq_ring_window(w, B_c, int((t + 1u) * kS_c), L);
	const uint A    = x * FITQ_K0[ph];
	if (code == FITQ_CODE_T3P5) {
		const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
		const uint fv = fitq_fine_word(w + W_c, t, 2u);
		return cv + (fv << 2);
	}
	const uint B  = x * FITQ_K1[ph];
	const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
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
template <uint LD, uint CODE>
inline void fitq_load_b_tile_packed(threadgroup half   *sh_B,
				    device const uchar *W,
				    device const half  *s_row,
				    uint                row_first,
				    uint                n_valid,
				    uint                k0,
				    uint                K,
				    uint                w_row_bytes,
				    float               unit_f32,
				    uint                tid)
{
	static_assert((LD & 3u) == 0u, "fitq_load_b_tile_packed requires 4-half (8-byte) aligned LD");
	const uint rr0 = tid >> 3; /* 0..15 */
	const uint cg  = tid & 7u; /* 0..7  */
	const uint c0  = cg << 2;
	const uint k   = k0 + c0;
	if (k >= K) {
		#pragma unroll
		for (uint it = 0u; it < 4u; it++) {
			const uint rr = rr0 + (it << 4);
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(0.0h);
		}
		return;
	}

	constexpr uint w_words = (CODE == FITQ_CODE_T2)   ? 16u :
				 (CODE == FITQ_CODE_T2P5) ? 20u :
				 (CODE == FITQ_CODE_T3)   ? 24u :
				 (CODE == FITQ_CODE_T3P5) ? 28u :
				 (CODE == FITQ_CODE_T4)   ? 32u :
				 (CODE == FITQ_CODE_T5)   ? 40u : 48u;
	constexpr float centre = (CODE <= FITQ_CODE_T3)   ? (32347.0f * (1.0f / 256.0f)) :
				 (CODE == FITQ_CODE_T3P5) ? (5376.0f  * (1.0f / 256.0f)) :
				 (CODE == FITQ_CODE_T4)   ? (7296.0f  * (1.0f / 256.0f)) :
				 (CODE == FITQ_CODE_T5)   ? (29312.0f * (1.0f / 256.0f)) :
							    (28800.0f * (1.0f / 256.0f));

	const uint cg4  = cg & 3u;
	const uint step = (rr0 << 2) | cg4;
	const uint jt   = k >> 4;
	device const uchar *tp_bytes = W + ulong(row_first >> 4) * ulong(w_row_bytes) +
				       ulong(jt) * ulong(w_words) * 4ul;

	if (CODE <= FITQ_CODE_T3) {
		constexpr uint kS = (CODE == FITQ_CODE_T2) ? 8u : ((CODE == FITQ_CODE_T2P5) ? 10u : 12u);
		constexpr uint B  = w_words << 5;
		const uint e      = (step + 1u) * kS;
		const uint start  = (e >= 32u) ? (e - 32u) : (e + B - 32u);
		const uint wi     = start >> 5;
		const uint bo     = start & 31u;
		const uint wn     = (wi + 1u == w_words) ? 0u : (wi + 1u);
		const uint rsh    = 32u - bo;
		const uint syav_k = FITQ_SYAV_K[cg4];
		#pragma unroll
		for (uint it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
			const uint rr = rr0 + (it << 4);
			if (rr >= n_valid) {
				*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(0.0h);
				continue;
			}
			device const uint *tp = (device const uint *)tp_bytes;
			const uint a  = tp[wi];
			const uint x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
			const uint r1 = x * syav_k;
			const uint y  = r1 & 0x87878787u;
			const uint qw = (y + (y << 4)) + r1;
			const float sc = unit_f32 * float(s_row[row_first + rr]);
			const float bc = -centre * sc;
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(
				half(fma(float(qw & 0xFFu),         sc, bc)),
				half(fma(float((qw >> 8) & 0xFFu),  sc, bc)),
				half(fma(float((qw >> 16) & 0xFFu), sc, bc)),
				half(fma(float((qw >> 24) & 0xFFu), sc, bc)));
		}
		return;
	}

	if (CODE == FITQ_CODE_T3P5) {
		const uint e     = (step + 1u) * 6u;
		const uint start = (e >= 24u) ? (e - 24u) : (e + 360u);
		const uint wi    = start >> 5;
		const uint bo    = start & 31u;
		const uint wn    = (wi + 1u == 12u) ? 0u : (wi + 1u);
		const uint k0_c  = FITQ_K0[cg4];
		const uint fi    = 12u + (step >> 2);
		const uint fsh   = cg4 << 1;
		#pragma unroll
		for (uint it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
			const uint rr = rr0 + (it << 4);
			if (rr >= n_valid) {
				*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(0.0h);
				continue;
			}
			device const uint *tp = (device const uint *)tp_bytes;
			const uint a  = tp[wi];
			const uint x  = (bo <= 8u)
						? ((a >> (8u - bo)) & 0xFFFFFFu)
						: (((a << (bo - 8u)) | (tp[wn] >> (40u - bo))) & 0xFFFFFFu);
			const uint A  = x * k0_c;
			const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
			const uint fv = (tp[fi] >> fsh) & 0x03030303u;
			const uint qw = cv + (fv << 2);
			const float sc = unit_f32 * float(s_row[row_first + rr]);
			const float bc = -centre * sc;
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(
				half(fma(float(qw & 0xFFu),         sc, bc)),
				half(fma(float((qw >> 8) & 0xFFu),  sc, bc)),
				half(fma(float((qw >> 16) & 0xFFu), sc, bc)),
				half(fma(float((qw >> 24) & 0xFFu), sc, bc)));
		}
		return;
	}

	const uint e     = (step + 1u) << 3;
	const uint start = (e >= 32u) ? (e - 32u) : (e + 480u);
	const uint wi    = start >> 5;
	const uint bo    = start & 31u;
	const uint wn    = (wi + 1u) & 15u;
	const uint rsh   = 32u - bo;
	const uint k0_c  = FITQ_K0[cg4];
	const uint k1_c  = FITQ_K1[cg4];

	if (CODE == FITQ_CODE_T4) {
		const uint fi  = 16u + (step >> 2);
		const uint fsh = cg4 << 1;
		#pragma unroll
		for (uint it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
			const uint rr = rr0 + (it << 4);
			if (rr >= n_valid) {
				*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(0.0h);
				continue;
			}
			device const uint *tp = (device const uint *)tp_bytes;
			const uint a  = tp[wi];
			const uint x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
			const uint A  = x * k0_c;
			const uint B  = x * k1_c;
			const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
			const uint fv = (tp[fi] >> fsh) & 0x03030303u;
			const uint qw = cv + (fv << 2);
			const float sc = unit_f32 * float(s_row[row_first + rr]);
			const float bc = -centre * sc;
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(
				half(fma(float(qw & 0xFFu),         sc, bc)),
				half(fma(float((qw >> 8) & 0xFFu),  sc, bc)),
				half(fma(float((qw >> 16) & 0xFFu), sc, bc)),
				half(fma(float((qw >> 24) & 0xFFu), sc, bc)));
		}
		return;
	}

	if (CODE == FITQ_CODE_T5) {
		const uint g   = step >> 3;
		const uint s   = step & 7u;
		const uint fb  = 16u + 3u * g;
		uint fi0 = fb, sh0 = 0u, m0 = 0x07070707u;
		uint fi1 = fb, sh1 = 0u, m1 = 0u;
		if (s == 1u) {
			sh0 = 3u;
		} else if (s == 2u) {
			fi0 = fb + 1u;
		} else if (s == 3u) {
			fi0 = fb + 1u; sh0 = 3u;
		} else if (s == 4u) {
			fi0 = fb + 2u;
		} else if (s == 5u) {
			fi0 = fb + 2u; sh0 = 3u;
		} else if (s == 6u) {
			sh0 = 6u; m0 = 0x03030303u;
			fi1 = fb + 1u; sh1 = 4u; m1 = 0x04040404u;
		} else if (s == 7u) {
			fi0 = fb + 1u; sh0 = 7u; m0 = 0x01010101u;
			fi1 = fb + 2u; sh1 = 5u; m1 = 0x06060606u;
		}
		const bool two_words = (s >= 6u);
		#pragma unroll
		for (uint it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
			const uint rr = rr0 + (it << 4);
			if (rr >= n_valid) {
				*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(0.0h);
				continue;
			}
			device const uint *tp = (device const uint *)tp_bytes;
			const uint a  = tp[wi];
			const uint x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
			const uint A  = x * k0_c;
			const uint B  = x * k1_c;
			const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
			uint       fv = (tp[fi0] >> sh0) & m0;
			if (two_words)
				fv |= (tp[fi1] >> sh1) & m1;
			const uint qw = (cv << 2) + 7u * fv;
			const float sc = unit_f32 * float(s_row[row_first + rr]);
			const float bc = -centre * sc;
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(
				half(fma(float(qw & 0xFFu),         sc, bc)),
				half(fma(float((qw >> 8) & 0xFFu),  sc, bc)),
				half(fma(float((qw >> 16) & 0xFFu), sc, bc)),
				half(fma(float((qw >> 24) & 0xFFu), sc, bc)));
		}
		return;
	}

	/* FITQ_CODE_T6 */
	const uint fi  = 16u + (step >> 1);
	const uint fsh = (step & 1u) << 2;
	#pragma unroll
	for (uint it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
		const uint rr = rr0 + (it << 4);
		if (rr >= n_valid) {
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(0.0h);
			continue;
		}
		device const uint *tp = (device const uint *)tp_bytes;
		const uint a  = tp[wi];
		const uint x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
		const uint A  = x * k0_c;
		const uint B  = x * k1_c;
		const uint cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
		const uint fv = (tp[fi] >> fsh) & 0x0F0F0F0Fu;
		const uint qw = (cv << 2) + 3u * fv;
		const float sc = unit_f32 * float(s_row[row_first + rr]);
		const float bc = -centre * sc;
		*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(
			half(fma(float(qw & 0xFFu),         sc, bc)),
			half(fma(float((qw >> 8) & 0xFFu),  sc, bc)),
			half(fma(float((qw >> 16) & 0xFFu), sc, bc)),
			half(fma(float((qw >> 24) & 0xFFu), sc, bc)));
	}
}

template <uint LD>
inline bool fitq_load_b_tile_try_packed(threadgroup half   *sh_B,
					device const uchar *W,
					device const half  *s_row,
					uint                row_first,
					uint                n_valid,
					uint                k0,
					uint                K,
					uint                w_row_bytes,
					uint                code,
					float               unit_f32,
					uint                tid)
{
	switch (code) {
	case FITQ_CODE_T2:   fitq_load_b_tile_packed<LD, FITQ_CODE_T2>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid);   return true;
	case FITQ_CODE_T2P5: fitq_load_b_tile_packed<LD, FITQ_CODE_T2P5>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid); return true;
	case FITQ_CODE_T3:   fitq_load_b_tile_packed<LD, FITQ_CODE_T3>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid);   return true;
	case FITQ_CODE_T3P5: fitq_load_b_tile_packed<LD, FITQ_CODE_T3P5>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid); return true;
	case FITQ_CODE_T4:   fitq_load_b_tile_packed<LD, FITQ_CODE_T4>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid);   return true;
	case FITQ_CODE_T5:   fitq_load_b_tile_packed<LD, FITQ_CODE_T5>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid);   return true;
	default:             fitq_load_b_tile_packed<LD, FITQ_CODE_T6>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid);   return true;
	}
}

template <uint LD, typename T>
inline bool fitq_load_b_tile_try_packed(threadgroup T      *,
					device const uchar *,
					device const half  *,
					uint, uint, uint, uint, uint, uint, float, uint)
{
	return false;
}

template <typename T, uint LD>
inline void fitq_load_b_tile(threadgroup T        *sh_B,
			     device const uchar   *W,
			     device const half    *s_row,
			     uint                  row_first,
			     uint                  n_valid,
			     uint                  k0,
			     uint                  K,
			     uint                  w_row_bytes,
			     uint                  kind,
			     uint                  code,
			     float                 unit_f32,
			     uint                  w_words,
			     uint                  tid)
{
	if (kind == FITQ_KIND_PACKED && (row_first & 15u) == 0u &&
	    fitq_load_b_tile_try_packed<LD>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, code, unit_f32, tid))
		return;

	/* 128 threads cooperatively decode 64 rows x 8 groups of 4 cols = 512 4-element groups (4 groups/thread). */
	const float centre = (kind == FITQ_KIND_PACKED || kind == FITQ_KIND_PACKEDROW)
				     ? fitq_centre_f32(code)
				     : 128.0f;
	for (uint idx = tid; idx < 64u * 8u; idx += 128u) {
		const uint rr = idx >> 3;         /* 0..63 */
		const uint cg = idx & 7u;         /* 0..7 (each group = 4 cols) */
		const uint r  = row_first + rr;
		const uint c0 = cg * 4u;
		const uint k  = k0 + c0;
		if (rr >= n_valid || k >= K) {
			sh_B[rr * LD + c0 + 0u] = T(0.0f);
			sh_B[rr * LD + c0 + 1u] = T(0.0f);
			sh_B[rr * LD + c0 + 2u] = T(0.0f);
			sh_B[rr * LD + c0 + 3u] = T(0.0f);
			continue;
		}
		const float sr = float(s_row[r]);
		if (kind == FITQ_KIND_PLAIN8 || kind == FITQ_KIND_INT8ROW) {
			device const uchar *rp = W + ulong(r) * ulong(w_row_bytes) + ulong(k);
			sh_B[rr * LD + c0 + 0u] = (k + 0u < K) ? T(sr * float(int(rp[0]) - 128)) : T(0.0f);
			sh_B[rr * LD + c0 + 1u] = (k + 1u < K) ? T(sr * float(int(rp[1]) - 128)) : T(0.0f);
			sh_B[rr * LD + c0 + 2u] = (k + 2u < K) ? T(sr * float(int(rp[2]) - 128)) : T(0.0f);
			sh_B[rr * LD + c0 + 3u] = (k + 3u < K) ? T(sr * float(int(rp[3]) - 128)) : T(0.0f);
		} else if (kind == FITQ_KIND_PACKEDROW) {
			const uint piece_idx   = k >> 8;
			const uint in_piece    = k & 255u;
			const uint piece_start = piece_idx << 8;
			const uint piece_vals  = min(256u, K - piece_start);
			device const uint *wp  = (device const uint *)(W + ulong(r) * ulong(w_row_bytes)) +
						 ulong(piece_idx) * ulong(w_words);
			const uint step = in_piece >> 2;
			const uint qw   = (piece_vals == 256u)
						  ? fitq_decode_tile_step(wp, code, step)
						  : fitq_decode_ring_step(wp, code, piece_vals, step);
			const float sc = unit_f32 * sr;
			const float bc = -centre * sc;
			sh_B[rr * LD + c0 + 0u] = T(fma(float(qw & 0xFFu),         sc, bc));
			sh_B[rr * LD + c0 + 1u] = T(fma(float((qw >> 8) & 0xFFu),  sc, bc));
			sh_B[rr * LD + c0 + 2u] = T(fma(float((qw >> 16) & 0xFFu), sc, bc));
			sh_B[rr * LD + c0 + 3u] = T(fma(float((qw >> 24) & 0xFFu), sc, bc));
		} else {
			const uint tr = r >> 4;
			const uint lr = r & 15u;
			const uint jt = k >> 4;
			const uint step = (lr << 2) | (cg & 3u);
			device const uint *tp = (device const uint *)(W + ulong(tr) * ulong(w_row_bytes) +
								      ulong(jt) * ulong(w_words) * 4ul);
			const uint qw = fitq_decode_tile_step(tp, code, step);
			const float sc = unit_f32 * sr;
			const float bc = -centre * sc;
			sh_B[rr * LD + c0 + 0u] = T(fma(float(qw & 0xFFu),         sc, bc));
			sh_B[rr * LD + c0 + 1u] = T(fma(float((qw >> 8) & 0xFFu),  sc, bc));
			sh_B[rr * LD + c0 + 2u] = T(fma(float((qw >> 16) & 0xFFu), sc, bc));
			sh_B[rr * LD + c0 + 3u] = T(fma(float((qw >> 24) & 0xFFu), sc, bc));
		}
	}
}

inline void fitq_resolve_expert(device const uchar *W_base,
				ulong               w_stride,
				uint                local_exp,
				uint                base_flags,
				uint                base_rb,
				uint                base_w_words,
				float               base_unit,
				uint                K,
				thread device const uchar *&out_w,
				thread uint               &out_kind,
				thread uint               &out_code,
				thread uint               &out_rot_out,
				thread uint               &out_rb,
				thread uint               &out_w_words,
				thread float              &out_unit)
{
	device const uchar *ebase = W_base + ulong(local_exp) * w_stride;
	if ((base_flags & FITQ_FLAG_MIXED_EXP) != 0u) {
		device const FitqDeviceExpertMeta *em = (device const FitqDeviceExpertMeta *)ebase;
		const uint ef = em->flags;
		out_w       = ebase + 16ul;
		out_kind    = ef & 0x7u;
		out_code    = (ef >> 3) & 0x7u;
		out_rot_out = 1u << ((ef >> 10) & 0x7u);
		out_w_words = em->w_words;
		out_rb      = (out_kind == FITQ_KIND_PACKED) ? ((K >> 4) * out_w_words * 4u) : K;
		out_unit    = as_type<float>(em->unit_f32_bits);
	} else {
		out_w       = ebase;
		out_kind    = base_flags & 0x7u;
		out_code    = (base_flags >> 3) & 0x7u;
		out_rot_out = 1u << ((base_flags >> 10) & 0x7u);
		out_rb      = base_rb;
		out_w_words = base_w_words;
		out_unit    = base_unit;
	}
}

#ifndef CINDER_METAL4_COMPANION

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

/* -------------------------------------------------------------------------- */
/* 1. Standalone input rotation pre-pass (rot_in in 2..4096)                  */
/*    - rot_in <= 128: Grid (ceil(K/128), n_tokens, 1), Threads (32, 1, 1)    */
/*    - rot_in >= 256: Grid (K/rot_in, n_tokens, 1), Threads min(256,rot/4)   */
/* -------------------------------------------------------------------------- */

kernel void fitq_rotate_in(device const float            *X       [[buffer(0)]],
			   device const uint             *sign_in [[buffer(1)]],
			   device float                  *X_rot   [[buffer(2)]],
			   constant MetalFitqRotateInParams &p    [[buffer(3)]],
			   threadgroup float             *sh      [[threadgroup(0)]],
			   uint2 tgid                             [[threadgroup_position_in_grid]],
			   uint  tid                              [[thread_index_in_threadgroup]],
			   uint2 tg_dim                           [[threads_per_threadgroup]])
{
	const uint tg_size = tg_dim.x;
	const uint tok = tgid.y;
	if (tok >= p.n_tokens)
		return;
	device const float *xrow = X + ulong(tok) * ulong(p.K);
	device float       *orow = X_rot + ulong(tok) * ulong(p.K);

	if (p.rot_in <= 128u) {
		const uint b0 = tgid.x * 128u;
		if (b0 >= p.K)
			return;
		const uint lane = tid & 31u;
		float v[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint k = b0 + (lane << 2) + i;
			float x = (k < p.K) ? xrow[k] : 0.0f;
			if (k < p.K && p.has_sign_in != 0u)
				x *= fitq_sign_bit(sign_in, k);
			v[i] = x;
		}
		fitq_simd_fwht_4(v, p.rot_in, lane);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint k = b0 + (lane << 2) + i;
			if (k < p.K)
				orow[k] = v[i];
		}
		return;
	}

	const uint b0 = tgid.x * p.rot_in;
	if (b0 >= p.K)
		return;
	fitq_tg_fwht_large_store(sh, xrow, sign_in, orow, b0, p.rot_in, p.has_sign_in, tid, tg_size);
}

/* -------------------------------------------------------------------------- */
/* 2. In-place output inverse rotation epilogue (rot_out in 2..128)           */
/*    Grid: (ceil(R / 128), n_tokens, 1), Threads: (32, 1, 1) (0 barriers)    */
/* -------------------------------------------------------------------------- */

kernel void fitq_rotate_out(device float                   *Y         [[buffer(0)]],
			    device const uint              *out_signs [[buffer(1)]],
			    device const float             *bias      [[buffer(2)]],
			    constant MetalFitqRotateOutParams &p      [[buffer(3)]],
			    uint2 tgid                                [[threadgroup_position_in_grid]],
			    uint  lane                                [[thread_index_in_simdgroup]])
{
	const uint tok = tgid.y;
	const uint b0  = tgid.x * 128u;
	if (tok >= p.n_tokens || b0 >= p.R)
		return;

	device float *yrow = Y + ulong(tok) * ulong(p.R);
	float v[4];
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint r = b0 + (lane << 2) + i;
		v[i] = (r < p.R) ? yrow[r] : 0.0f;
	}
	fitq_simd_fwht_4(v, p.rot_out, lane);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint r = b0 + (lane << 2) + i;
		if (r < p.R) {
			float val = v[i] * fitq_sign_bit(out_signs, r + p.out_signs_phase);
			if (p.has_bias != 0u)
				val += bias[r];
			yrow[r] = val;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 3. Unrotated embedding lookups: int8row (256 threads) & packedrow (64 th.) */
/*    Grid: (ceil(d_model / 256), n_tokens, 1)                                */
/* -------------------------------------------------------------------------- */

kernel void embed_lookup_fitq_int8row(device const int             *token_ids [[buffer(0)]],
				      device const uchar           *W         [[buffer(1)]],
				      device const half            *scales    [[buffer(2)]],
				      device float                 *out       [[buffer(3)]],
				      constant MetalFitqEmbedParams &p        [[buffer(4)]],
				      uint2 tgid                              [[threadgroup_position_in_grid]],
				      uint  tid                               [[thread_index_in_threadgroup]])
{
	const uint tok = tgid.y;
	const uint col = tgid.x * 256u + tid;
	if (tok >= p.n_tokens || col >= p.d_model)
		return;
	const int id = token_ids[tok];
	if (id < 0 || uint(id) >= p.vocab_size) {
		out[ulong(tok) * ulong(p.d_model) + ulong(col)] = 0.0f;
		return;
	}
	const uint r = uint(id);
	const float sc = float(scales[r]);
	const uchar u  = W[ulong(r) * ulong(p.w_row_bytes) + ulong(col)];
	out[ulong(tok) * ulong(p.d_model) + ulong(col)] = sc * float(int(u) - 128);
}

kernel void embed_lookup_fitq_packedrow(device const int             *token_ids [[buffer(0)]],
					device const uint            *W         [[buffer(1)]],
					device const half            *scales    [[buffer(2)]],
					device float                 *out       [[buffer(3)]],
					constant MetalFitqEmbedParams &p        [[buffer(4)]],
					uint2 tgid                              [[threadgroup_position_in_grid]],
					uint  tid                               [[thread_index_in_threadgroup]])
{
	/* Each thread decodes 4 consecutive values (one step) of the row piece covering its cols. */
	const uint tok = tgid.y;
	const uint grp = tgid.x * 64u + tid; /* 4 values per thread */
	const uint col = grp * 4u;
	if (tok >= p.n_tokens || col >= p.d_model)
		return;
	const int id = token_ids[tok];
	device float *dst = out + ulong(tok) * ulong(p.d_model) + ulong(col);
	if (id < 0 || uint(id) >= p.vocab_size) {
		dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f;
		return;
	}
	const uint r = uint(id);
	const float sc = float(scales[r]);
	const float centre = fitq_centre_f32(p.code);
	const uint piece_idx = col >> 8;
	const uint in_piece  = col & 255u;
	const uint piece_start = piece_idx << 8;
	const uint piece_vals  = min(256u, p.d_model - piece_start);
	device const uint *wp  = W + ulong(r) * ulong(p.row_words) + ulong(piece_idx) * ulong(p.w_words);
	const uint step = in_piece >> 2;
	const uint qw = (piece_vals == 256u)
				? fitq_decode_tile_step(wp, p.code, step)
				: fitq_decode_ring_step(wp, p.code, piece_vals, step);
	dst[0] = ((float(qw & 0xFFu)         - centre) * p.unit_f32) * sc;
	dst[1] = ((float((qw >> 8) & 0xFFu)  - centre) * p.unit_f32) * sc;
	dst[2] = ((float((qw >> 16) & 0xFFu) - centre) * p.unit_f32) * sc;
	dst[3] = ((float((qw >> 24) & 0xFFu) - centre) * p.unit_f32) * sc;
}

/* -------------------------------------------------------------------------- */
/* 4. High-occupancy coalesced Decode / Scalar GEMV                           */
/*    - FITQ_KIND_PACKED (and MoE Packed/Plain8): 128 threads (4 simdgroups)  */
/*      per 16 output rows (full 16x16 tile strip, 2 rows/lane, 4-way K-split */
/*      with 2x K-tile unrolling; single 256-byte TG reduction at epilogue)   */
/*      Grid: (R / 16, n_tokens, 1), Threads: (128, 1, 1)                     */
/*    - Plain8 / Int8Row / PackedRow (dense): 128 threads per 4 rows          */
/*      Grid: (ceil(R / 4), n_tokens, 1), Threads: (128, 1, 1)                */
/*    When rot_out > 1, output rotation + bias are applied by fitq_rotate_out */
/* -------------------------------------------------------------------------- */

inline float fitq_fma_u8x4(float4 xv, uint qw, float centre, float acc)
{
	acc = fma(xv.x, float(qw & 0xFFu)         - centre, acc);
	acc = fma(xv.y, float((qw >> 8) & 0xFFu)  - centre, acc);
	acc = fma(xv.z, float((qw >> 16) & 0xFFu) - centre, acc);
	acc = fma(xv.w, float((qw >> 24) & 0xFFu) - centre, acc);
	return acc;
}

template <uint CODE>
inline float2 fitq_dot_packed_lane2(device const uint   *tp,
				    device const float4 *x4,
				    uint                 n_ktiles,
				    uint                 step0,
				    uint                 cg,
				    uint                 sg,
				    uint                 n_sg)
{
	float acc0 = 0.0f;
	float acc1 = 0.0f;

	if (CODE <= FITQ_CODE_T3) {
		constexpr uint  kS      = (CODE == FITQ_CODE_T2) ? 8u : ((CODE == FITQ_CODE_T2P5) ? 10u : 12u);
		constexpr uint  nw      = (CODE == FITQ_CODE_T2) ? 16u : ((CODE == FITQ_CODE_T2P5) ? 20u : 24u);
		constexpr uint  half_nw = nw >> 1;
		constexpr uint  B       = nw << 5;
		constexpr float centre  = 32347.0f * (1.0f / 256.0f);
		const uint      e0      = (step0 + 1u) * kS;
		const uint      start0  = (e0 >= 32u) ? (e0 - 32u) : (e0 + B - 32u);
		const uint      wi0     = start0 >> 5;
		const uint      bo      = start0 & 31u;
		const uint      wn0     = (wi0 + 1u == nw) ? 0u : (wi0 + 1u);
		const uint      wi1     = (wi0 >= half_nw) ? (wi0 - half_nw) : (wi0 + half_nw);
		const uint      wn1     = (wn0 >= half_nw) ? (wn0 - half_nw) : (wn0 + half_nw);
		const uint      rsh     = 32u - bo;
		const uint      syav_k  = FITQ_SYAV_K[cg];
		const uint step1_w = nw * n_sg;
		const uint step2_w = step1_w << 1;
		const uint jt_step = n_sg << 1;
		tp += ulong(sg) * ulong(nw);
		uint jt = sg;
		for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
			device const uint *tp1 = tp + step1_w;
			const uint   a0_0 = tp[wi0];
			const uint   a1_0 = tp[wi1];
			const uint   b0_0 = (bo == 0u) ? 0u : tp[wn0];
			const uint   b1_0 = (bo == 0u) ? 0u : tp[wn1];
			const float4 xv0  = x4[(jt << 2) | cg];
			const uint   a0_1 = tp1[wi0];
			const uint   a1_1 = tp1[wi1];
			const uint   b0_1 = (bo == 0u) ? 0u : tp1[wn0];
			const uint   b1_1 = (bo == 0u) ? 0u : tp1[wn1];
			const float4 xv1  = x4[((jt + n_sg) << 2) | cg];
			const uint x0_0 = (bo == 0u) ? a0_0 : ((a0_0 << bo) | (b0_0 >> rsh));
			const uint r0_0 = x0_0 * syav_k;
			const uint y0_0 = r0_0 & 0x87878787u;
			acc0 = fitq_fma_u8x4(xv0, (y0_0 + (y0_0 << 4)) + r0_0, centre, acc0);

			const uint x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
			const uint r1_0 = x1_0 * syav_k;
			const uint y1_0 = r1_0 & 0x87878787u;
			acc1 = fitq_fma_u8x4(xv0, (y1_0 + (y1_0 << 4)) + r1_0, centre, acc1);

			const uint x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
			const uint r0_1 = x0_1 * syav_k;
			const uint y0_1 = r0_1 & 0x87878787u;
			acc0 = fitq_fma_u8x4(xv1, (y0_1 + (y0_1 << 4)) + r0_1, centre, acc0);

			const uint x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
			const uint r1_1 = x1_1 * syav_k;
			const uint y1_1 = r1_1 & 0x87878787u;
			acc1 = fitq_fma_u8x4(xv1, (y1_1 + (y1_1 << 4)) + r1_1, centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint   a0 = tp[wi0];
			const uint   a1 = tp[wi1];
			const uint   x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
			const uint   x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
			const float4 xv = x4[(jt << 2) | cg];
			const uint   r0 = x0 * syav_k;
			const uint   y0 = r0 & 0x87878787u;
			acc0 = fitq_fma_u8x4(xv, (y0 + (y0 << 4)) + r0, centre, acc0);
			const uint   r1 = x1 * syav_k;
			const uint   y1 = r1 & 0x87878787u;
			acc1 = fitq_fma_u8x4(xv, (y1 + (y1 << 4)) + r1, centre, acc1);
		}
		return float2(acc0, acc1);
	}

	if (CODE == FITQ_CODE_T3P5) {
		constexpr float centre = 5376.0f * (1.0f / 256.0f);
		const uint      e0     = (step0 + 1u) * 6u;
		const uint      start0 = (e0 >= 24u) ? (e0 - 24u) : (e0 + 360u);
		const uint      wi0    = start0 >> 5;
		const uint      bo     = start0 & 31u;
		const uint      wn0    = (wi0 + 1u == 12u) ? 0u : (wi0 + 1u);
		const uint      wi1    = (wi0 >= 6u) ? (wi0 - 6u) : (wi0 + 6u);
		const uint      wn1    = (wn0 >= 6u) ? (wn0 - 6u) : (wn0 + 6u);
		const uint      k0_c   = FITQ_K0[cg];
		const uint      fi0    = 12u + (step0 >> 2);
		const uint      fi1    = fi0 + 8u;
		const uint      fsh    = cg << 1;
		const uint step1_w = 28u * n_sg;
		const uint step2_w = step1_w << 1;
		const uint jt_step = n_sg << 1;
		tp += ulong(sg) * 28ul;
		uint jt = sg;
		for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
			device const uint *tp1 = tp + step1_w;
			const uint   a0_0 = tp[wi0];
			const uint   a1_0 = tp[wi1];
			const uint   b0_0 = (bo <= 8u) ? 0u : tp[wn0];
			const uint   b1_0 = (bo <= 8u) ? 0u : tp[wn1];
			const uint   f0_0 = tp[fi0];
			const uint   f1_0 = tp[fi1];
			const float4 xv0  = x4[(jt << 2) | cg];
			const uint   a0_1 = tp1[wi0];
			const uint   a1_1 = tp1[wi1];
			const uint   b0_1 = (bo <= 8u) ? 0u : tp1[wn0];
			const uint   b1_1 = (bo <= 8u) ? 0u : tp1[wn1];
			const uint   f0_1 = tp1[fi0];
			const uint   f1_1 = tp1[fi1];
			const float4 xv1  = x4[((jt + n_sg) << 2) | cg];
			const uint x0_0 = (bo <= 8u) ? ((a0_0 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a0_0 << (bo - 8u)) | (b0_0 >> (40u - bo))) & 0xFFFFFFu);
			const uint A0_0 = x0_0 * k0_c;
			const uint c0_0 = (A0_0 & 0x0F0F0F0Fu) + ((A0_0 >> 4) & 0x0F0F0F0Fu);
			acc0 = fitq_fma_u8x4(xv0, c0_0 + (((f0_0 >> fsh) & 0x03030303u) << 2), centre, acc0);

			const uint x1_0 = (bo <= 8u) ? ((a1_0 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a1_0 << (bo - 8u)) | (b1_0 >> (40u - bo))) & 0xFFFFFFu);
			const uint A1_0 = x1_0 * k0_c;
			const uint c1_0 = (A1_0 & 0x0F0F0F0Fu) + ((A1_0 >> 4) & 0x0F0F0F0Fu);
			acc1 = fitq_fma_u8x4(xv0, c1_0 + (((f1_0 >> fsh) & 0x03030303u) << 2), centre, acc1);

			const uint x0_1 = (bo <= 8u) ? ((a0_1 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a0_1 << (bo - 8u)) | (b0_1 >> (40u - bo))) & 0xFFFFFFu);
			const uint A0_1 = x0_1 * k0_c;
			const uint c0_1 = (A0_1 & 0x0F0F0F0Fu) + ((A0_1 >> 4) & 0x0F0F0F0Fu);
			acc0 = fitq_fma_u8x4(xv1, c0_1 + (((f0_1 >> fsh) & 0x03030303u) << 2), centre, acc0);

			const uint x1_1 = (bo <= 8u) ? ((a1_1 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a1_1 << (bo - 8u)) | (b1_1 >> (40u - bo))) & 0xFFFFFFu);
			const uint A1_1 = x1_1 * k0_c;
			const uint c1_1 = (A1_1 & 0x0F0F0F0Fu) + ((A1_1 >> 4) & 0x0F0F0F0Fu);
			acc1 = fitq_fma_u8x4(xv1, c1_1 + (((f1_1 >> fsh) & 0x03030303u) << 2), centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint   a0 = tp[wi0];
			const uint   a1 = tp[wi1];
			const uint   x0 = (bo <= 8u) ? ((a0 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a0 << (bo - 8u)) | (tp[wn0] >> (40u - bo))) & 0xFFFFFFu);
			const uint   x1 = (bo <= 8u) ? ((a1 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a1 << (bo - 8u)) | (tp[wn1] >> (40u - bo))) & 0xFFFFFFu);
			const float4 xv = x4[(jt << 2) | cg];
			const uint   A0 = x0 * k0_c;
			const uint   c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu);
			acc0 = fitq_fma_u8x4(xv, c0 + (((tp[fi0] >> fsh) & 0x03030303u) << 2), centre, acc0);
			const uint   A1 = x1 * k0_c;
			const uint   c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu);
			acc1 = fitq_fma_u8x4(xv, c1 + (((tp[fi1] >> fsh) & 0x03030303u) << 2), centre, acc1);
		}
		return float2(acc0, acc1);
	}

	/* Split-trellis Q3 codes: T4 (W=32), T5 (W=40), T6 (W=48) */
	constexpr uint  w_words = (CODE == FITQ_CODE_T4) ? 32u : ((CODE == FITQ_CODE_T5) ? 40u : 48u);
	constexpr float centre  = (CODE == FITQ_CODE_T4) ? (7296.0f * (1.0f / 256.0f))
							 : ((CODE == FITQ_CODE_T5) ? (29312.0f * (1.0f / 256.0f))
										   : (28800.0f * (1.0f / 256.0f)));
	const uint e0     = (step0 + 1u) << 3;
	const uint start0 = (e0 >= 32u) ? (e0 - 32u) : (e0 + 480u);
	const uint wi0    = start0 >> 5;
	const uint bo     = start0 & 31u;
	const uint wn0    = (wi0 + 1u) & 15u;
	const uint wi1    = (wi0 + 8u) & 15u;
	const uint wn1    = (wn0 + 8u) & 15u;
	const uint rsh    = 32u - bo;
	const uint k0_c   = FITQ_K0[cg];
	const uint k1_c   = FITQ_K1[cg];
	tp += ulong(sg) * ulong(w_words);
	uint jt = sg;

	const uint step1_w = w_words * n_sg;
	const uint step2_w = step1_w << 1;
	const uint jt_step = n_sg << 1;

	if (CODE == FITQ_CODE_T4) {
		const uint fi0 = 16u + (step0 >> 2);
		const uint fi1 = fi0 + 8u;
		const uint fsh = cg << 1;
		for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
			device const uint *tp1 = tp + step1_w;
			const uint   a0_0 = tp[wi0];
			const uint   a1_0 = tp[wi1];
			const uint   b0_0 = (bo == 0u) ? 0u : tp[wn0];
			const uint   b1_0 = (bo == 0u) ? 0u : tp[wn1];
			const uint   f0_0 = tp[fi0];
			const uint   f1_0 = tp[fi1];
			const float4 xv0  = x4[(jt << 2) | cg];
			const uint   a0_1 = tp1[wi0];
			const uint   a1_1 = tp1[wi1];
			const uint   b0_1 = (bo == 0u) ? 0u : tp1[wn0];
			const uint   b1_1 = (bo == 0u) ? 0u : tp1[wn1];
			const uint   f0_1 = tp1[fi0];
			const uint   f1_1 = tp1[fi1];
			const float4 xv1  = x4[((jt + n_sg) << 2) | cg];
			const uint x0_0 = (bo == 0u) ? a0_0 : ((a0_0 << bo) | (b0_0 >> rsh));
			const uint A0_0 = x0_0 * k0_c;
			const uint B0_0 = x0_0 * k1_c;
			const uint c0_0 = (A0_0 & 0x0F0F0F0Fu) + ((A0_0 >> 4) & 0x0F0F0F0Fu) + (B0_0 & 0x0F0F0F0Fu);
			acc0 = fitq_fma_u8x4(xv0, c0_0 + (((f0_0 >> fsh) & 0x03030303u) << 2), centre, acc0);

			const uint x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
			const uint A1_0 = x1_0 * k0_c;
			const uint B1_0 = x1_0 * k1_c;
			const uint c1_0 = (A1_0 & 0x0F0F0F0Fu) + ((A1_0 >> 4) & 0x0F0F0F0Fu) + (B1_0 & 0x0F0F0F0Fu);
			acc1 = fitq_fma_u8x4(xv0, c1_0 + (((f1_0 >> fsh) & 0x03030303u) << 2), centre, acc1);

			const uint x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
			const uint A0_1 = x0_1 * k0_c;
			const uint B0_1 = x0_1 * k1_c;
			const uint c0_1 = (A0_1 & 0x0F0F0F0Fu) + ((A0_1 >> 4) & 0x0F0F0F0Fu) + (B0_1 & 0x0F0F0F0Fu);
			acc0 = fitq_fma_u8x4(xv1, c0_1 + (((f0_1 >> fsh) & 0x03030303u) << 2), centre, acc0);

			const uint x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
			const uint A1_1 = x1_1 * k0_c;
			const uint B1_1 = x1_1 * k1_c;
			const uint c1_1 = (A1_1 & 0x0F0F0F0Fu) + ((A1_1 >> 4) & 0x0F0F0F0Fu) + (B1_1 & 0x0F0F0F0Fu);
			acc1 = fitq_fma_u8x4(xv1, c1_1 + (((f1_1 >> fsh) & 0x03030303u) << 2), centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint   a0 = tp[wi0];
			const uint   a1 = tp[wi1];
			const uint   x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
			const uint   x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
			const float4 xv = x4[(jt << 2) | cg];
			const uint   A0 = x0 * k0_c, B0 = x0 * k1_c;
			const uint   c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
			acc0 = fitq_fma_u8x4(xv, c0 + (((tp[fi0] >> fsh) & 0x03030303u) << 2), centre, acc0);
			const uint   A1 = x1 * k0_c, B1 = x1 * k1_c;
			const uint   c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);
			acc1 = fitq_fma_u8x4(xv, c1 + (((tp[fi1] >> fsh) & 0x03030303u) << 2), centre, acc1);
		}
		return float2(acc0, acc1);
	}

	if (CODE == FITQ_CODE_T5) {
		const uint g   = step0 >> 3;
		const uint s   = step0 & 7u;
		const uint fb  = 16u + 3u * g;
		uint fi0 = fb, sh0 = 0u, m0 = 0x07070707u;
		uint fi1 = fb, sh1 = 0u, m1 = 0u;
		if (s == 1u) {
			sh0 = 3u;
		} else if (s == 2u) {
			fi0 = fb + 1u;
		} else if (s == 3u) {
			fi0 = fb + 1u; sh0 = 3u;
		} else if (s == 4u) {
			fi0 = fb + 2u;
		} else if (s == 5u) {
			fi0 = fb + 2u; sh0 = 3u;
		} else if (s == 6u) {
			sh0 = 6u; m0 = 0x03030303u;
			fi1 = fb + 1u; sh1 = 4u; m1 = 0x04040404u;
		} else if (s == 7u) {
			fi0 = fb + 1u; sh0 = 7u; m0 = 0x01010101u;
			fi1 = fb + 2u; sh1 = 5u; m1 = 0x06060606u;
		}
		const bool two_words = (s >= 6u);
		const uint fi0_r1    = fi0 + 12u;
		const uint fi1_r1    = fi1 + 12u;
		for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
			device const uint *tp1 = tp + step1_w;
			const uint   a0_0 = tp[wi0];
			const uint   a1_0 = tp[wi1];
			const uint   b0_0 = (bo == 0u) ? 0u : tp[wn0];
			const uint   b1_0 = (bo == 0u) ? 0u : tp[wn1];
			const uint   f0a  = tp[fi0];
			const uint   f0b  = two_words ? tp[fi1] : 0u;
			const uint   f1a  = tp[fi0_r1];
			const uint   f1b  = two_words ? tp[fi1_r1] : 0u;
			const float4 xv0  = x4[(jt << 2) | cg];
			const uint   a0_1 = tp1[wi0];
			const uint   a1_1 = tp1[wi1];
			const uint   b0_1 = (bo == 0u) ? 0u : tp1[wn0];
			const uint   b1_1 = (bo == 0u) ? 0u : tp1[wn1];
			const uint   g0a  = tp1[fi0];
			const uint   g0b  = two_words ? tp1[fi1] : 0u;
			const uint   g1a  = tp1[fi0_r1];
			const uint   g1b  = two_words ? tp1[fi1_r1] : 0u;
			const float4 xv1  = x4[((jt + n_sg) << 2) | cg];

			const uint x0_0 = (bo == 0u) ? a0_0 : ((a0_0 << bo) | (b0_0 >> rsh));
			const uint A0_0 = x0_0 * k0_c, B0_0 = x0_0 * k1_c;
			const uint c0_0 = (A0_0 & 0x0F0F0F0Fu) + ((A0_0 >> 4) & 0x0F0F0F0Fu) + (B0_0 & 0x0F0F0F0Fu);
			const uint fv0_0 = ((f0a >> sh0) & m0) | (two_words ? ((f0b >> sh1) & m1) : 0u);
			acc0 = fitq_fma_u8x4(xv0, (c0_0 << 2) + 7u * fv0_0, centre, acc0);

			const uint x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
			const uint A1_0 = x1_0 * k0_c, B1_0 = x1_0 * k1_c;
			const uint c1_0 = (A1_0 & 0x0F0F0F0Fu) + ((A1_0 >> 4) & 0x0F0F0F0Fu) + (B1_0 & 0x0F0F0F0Fu);
			const uint fv1_0 = ((f1a >> sh0) & m0) | (two_words ? ((f1b >> sh1) & m1) : 0u);
			acc1 = fitq_fma_u8x4(xv0, (c1_0 << 2) + 7u * fv1_0, centre, acc1);

			const uint x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
			const uint A0_1 = x0_1 * k0_c, B0_1 = x0_1 * k1_c;
			const uint c0_1 = (A0_1 & 0x0F0F0F0Fu) + ((A0_1 >> 4) & 0x0F0F0F0Fu) + (B0_1 & 0x0F0F0F0Fu);
			const uint fv0_1 = ((g0a >> sh0) & m0) | (two_words ? ((g0b >> sh1) & m1) : 0u);
			acc0 = fitq_fma_u8x4(xv1, (c0_1 << 2) + 7u * fv0_1, centre, acc0);

			const uint x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
			const uint A1_1 = x1_1 * k0_c, B1_1 = x1_1 * k1_c;
			const uint c1_1 = (A1_1 & 0x0F0F0F0Fu) + ((A1_1 >> 4) & 0x0F0F0F0Fu) + (B1_1 & 0x0F0F0F0Fu);
			const uint fv1_1 = ((g1a >> sh0) & m0) | (two_words ? ((g1b >> sh1) & m1) : 0u);
			acc1 = fitq_fma_u8x4(xv1, (c1_1 << 2) + 7u * fv1_1, centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint   a0  = tp[wi0];
			const uint   a1  = tp[wi1];
			const uint   x0  = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
			const uint   x1  = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
			const float4 xv  = x4[(jt << 2) | cg];
			const uint   A0  = x0 * k0_c, B0 = x0 * k1_c;
			const uint   c0  = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
			uint         fv0 = (tp[fi0] >> sh0) & m0;
			if (two_words) fv0 |= (tp[fi1] >> sh1) & m1;
			acc0 = fitq_fma_u8x4(xv, (c0 << 2) + 7u * fv0, centre, acc0);
			const uint   A1  = x1 * k0_c, B1 = x1 * k1_c;
			const uint   c1  = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);
			uint         fv1 = (tp[fi0_r1] >> sh0) & m0;
			if (two_words) fv1 |= (tp[fi1_r1] >> sh1) & m1;
			acc1 = fitq_fma_u8x4(xv, (c1 << 2) + 7u * fv1, centre, acc1);
		}
		return float2(acc0, acc1);
	}

	/* FITQ_CODE_T6 */
	const uint fi0 = 16u + (step0 >> 1);
	const uint fi1 = fi0 + 16u;
	const uint fsh = (step0 & 1u) << 2;
	for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
		device const uint *tp1 = tp + step1_w;
		const uint   a0_0 = tp[wi0];
		const uint   a1_0 = tp[wi1];
		const uint   b0_0 = (bo == 0u) ? 0u : tp[wn0];
		const uint   b1_0 = (bo == 0u) ? 0u : tp[wn1];
		const uint   f0_0 = tp[fi0];
		const uint   f1_0 = tp[fi1];
		const float4 xv0  = x4[(jt << 2) | cg];
		const uint   a0_1 = tp1[wi0];
		const uint   a1_1 = tp1[wi1];
		const uint   b0_1 = (bo == 0u) ? 0u : tp1[wn0];
		const uint   b1_1 = (bo == 0u) ? 0u : tp1[wn1];
		const uint   f0_1 = tp1[fi0];
		const uint   f1_1 = tp1[fi1];
		const float4 xv1  = x4[((jt + n_sg) << 2) | cg];

		const uint x0_0 = (bo == 0u) ? a0_0 : ((a0_0 << bo) | (b0_0 >> rsh));
		const uint A0_0 = x0_0 * k0_c, B0_0 = x0_0 * k1_c;
		const uint c0_0 = (A0_0 & 0x0F0F0F0Fu) + ((A0_0 >> 4) & 0x0F0F0F0Fu) + (B0_0 & 0x0F0F0F0Fu);
		acc0 = fitq_fma_u8x4(xv0, (c0_0 << 2) + 3u * ((f0_0 >> fsh) & 0x0F0F0F0Fu), centre, acc0);

		const uint x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
		const uint A1_0 = x1_0 * k0_c, B1_0 = x1_0 * k1_c;
		const uint c1_0 = (A1_0 & 0x0F0F0F0Fu) + ((A1_0 >> 4) & 0x0F0F0F0Fu) + (B1_0 & 0x0F0F0F0Fu);
		acc1 = fitq_fma_u8x4(xv0, (c1_0 << 2) + 3u * ((f1_0 >> fsh) & 0x0F0F0F0Fu), centre, acc1);

		const uint x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
		const uint A0_1 = x0_1 * k0_c, B0_1 = x0_1 * k1_c;
		const uint c0_1 = (A0_1 & 0x0F0F0F0Fu) + ((A0_1 >> 4) & 0x0F0F0F0Fu) + (B0_1 & 0x0F0F0F0Fu);
		acc0 = fitq_fma_u8x4(xv1, (c0_1 << 2) + 3u * ((f0_1 >> fsh) & 0x0F0F0F0Fu), centre, acc0);

		const uint x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
		const uint A1_1 = x1_1 * k0_c, B1_1 = x1_1 * k1_c;
		const uint c1_1 = (A1_1 & 0x0F0F0F0Fu) + ((A1_1 >> 4) & 0x0F0F0F0Fu) + (B1_1 & 0x0F0F0F0Fu);
		acc1 = fitq_fma_u8x4(xv1, (c1_1 << 2) + 3u * ((f1_1 >> fsh) & 0x0F0F0F0Fu), centre, acc1);
	}
	if (jt < n_ktiles) {
		const uint   a0 = tp[wi0];
		const uint   a1 = tp[wi1];
		const uint   x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
		const uint   x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
		const float4 xv = x4[(jt << 2) | cg];
		const uint   A0 = x0 * k0_c, B0 = x0 * k1_c;
		const uint   c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
		acc0 = fitq_fma_u8x4(xv, (c0 << 2) + 3u * ((tp[fi0] >> fsh) & 0x0F0F0F0Fu), centre, acc0);
		const uint   A1 = x1 * k0_c, B1 = x1 * k1_c;
		const uint   c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);
		acc1 = fitq_fma_u8x4(xv, (c1 << 2) + 3u * ((tp[fi1] >> fsh) & 0x0F0F0F0Fu), centre, acc1);
	}
	return float2(acc0, acc1);
}

inline void fitq_dot_16rows_tg(device const uchar *W,
			       device const half  *s_row,
			       device const float *x_rot,
			       device float       *out_ptr,
			       device const float *bias,
			       uint                add_bias_now,
			       uint                row0,
			       uint                out_row0,
			       uint                K,
			       uint                w_row_bytes,
			       uint                kind,
			       uint                code,
			       float               unit_f32,
			       uint                w_words,
			       uint                sg,
			       uint                n_sg,
			       uint                lane,
			       threadgroup float  *sh_acc)
{
	(void)w_words;
	const uint local_r = lane >> 2; /* 0..7 */
	const uint cg      = lane & 3u; /* 0..3 */
	const uint tid     = (sg << 5) | lane;
	device const float4 *x4 = (device const float4 *)x_rot;
	float2 acc = float2(0.0f, 0.0f);

	if (kind == FITQ_KIND_PACKED) {
		const uint  tr       = row0 >> 4;
		const uint  step0    = (local_r << 2) | cg;
		const uint  n_ktiles = K >> 4;
		device const uint *tp = (device const uint *)(W + ulong(tr) * ulong(w_row_bytes));
		switch (code) {
		case FITQ_CODE_T2:   acc = fitq_dot_packed_lane2<FITQ_CODE_T2>(tp, x4, n_ktiles, step0, cg, sg, n_sg);   break;
		case FITQ_CODE_T2P5: acc = fitq_dot_packed_lane2<FITQ_CODE_T2P5>(tp, x4, n_ktiles, step0, cg, sg, n_sg); break;
		case FITQ_CODE_T3:   acc = fitq_dot_packed_lane2<FITQ_CODE_T3>(tp, x4, n_ktiles, step0, cg, sg, n_sg);   break;
		case FITQ_CODE_T3P5: acc = fitq_dot_packed_lane2<FITQ_CODE_T3P5>(tp, x4, n_ktiles, step0, cg, sg, n_sg); break;
		case FITQ_CODE_T4:   acc = fitq_dot_packed_lane2<FITQ_CODE_T4>(tp, x4, n_ktiles, step0, cg, sg, n_sg);   break;
		case FITQ_CODE_T5:   acc = fitq_dot_packed_lane2<FITQ_CODE_T5>(tp, x4, n_ktiles, step0, cg, sg, n_sg);   break;
		default:             acc = fitq_dot_packed_lane2<FITQ_CODE_T6>(tp, x4, n_ktiles, step0, cg, sg, n_sg);   break;
		}
	} else {
		/* FITQ_KIND_PLAIN8: K % 16 == 0, R % 16 == 0, row_bytes == K */
		const uint r0 = row0 + local_r;
		const uint r1 = r0 + 8u;
		device const uchar4 *rp4_0 = (device const uchar4 *)(W + ulong(r0) * ulong(w_row_bytes));
		device const uchar4 *rp4_1 = (device const uchar4 *)(W + ulong(r1) * ulong(w_row_bytes));
		const uint n_vec4  = K >> 2;
		const uint g_step1 = n_sg << 2;
		const uint g_step2 = g_step1 << 1;
		uint g = (sg << 2) | cg;
		for (; g + g_step1 < n_vec4; g += g_step2) {
			const uchar4 u0_0 = rp4_0[g];
			const uchar4 u1_0 = rp4_1[g];
			const float4 xv0  = x4[g];
			const uchar4 u0_1 = rp4_0[g + g_step1];
			const uchar4 u1_1 = rp4_1[g + g_step1];
			const float4 xv1  = x4[g + g_step1];
			acc.x = fma(xv0.x, float(int(u0_0.x) - 128), acc.x);
			acc.x = fma(xv0.y, float(int(u0_0.y) - 128), acc.x);
			acc.x = fma(xv0.z, float(int(u0_0.z) - 128), acc.x);
			acc.x = fma(xv0.w, float(int(u0_0.w) - 128), acc.x);
			acc.y = fma(xv0.x, float(int(u1_0.x) - 128), acc.y);
			acc.y = fma(xv0.y, float(int(u1_0.y) - 128), acc.y);
			acc.y = fma(xv0.z, float(int(u1_0.z) - 128), acc.y);
			acc.y = fma(xv0.w, float(int(u1_0.w) - 128), acc.y);
			acc.x = fma(xv1.x, float(int(u0_1.x) - 128), acc.x);
			acc.x = fma(xv1.y, float(int(u0_1.y) - 128), acc.x);
			acc.x = fma(xv1.z, float(int(u0_1.z) - 128), acc.x);
			acc.x = fma(xv1.w, float(int(u0_1.w) - 128), acc.x);
			acc.y = fma(xv1.x, float(int(u1_1.x) - 128), acc.y);
			acc.y = fma(xv1.y, float(int(u1_1.y) - 128), acc.y);
			acc.y = fma(xv1.z, float(int(u1_1.z) - 128), acc.y);
			acc.y = fma(xv1.w, float(int(u1_1.w) - 128), acc.y);
		}
		if (g < n_vec4) {
			const uchar4 u0 = rp4_0[g];
			const uchar4 u1 = rp4_1[g];
			const float4 xv = x4[g];
			acc.x = fma(xv.x, float(int(u0.x) - 128), acc.x);
			acc.x = fma(xv.y, float(int(u0.y) - 128), acc.x);
			acc.x = fma(xv.z, float(int(u0.z) - 128), acc.x);
			acc.x = fma(xv.w, float(int(u0.w) - 128), acc.x);
			acc.y = fma(xv.x, float(int(u1.x) - 128), acc.y);
			acc.y = fma(xv.y, float(int(u1.y) - 128), acc.y);
			acc.y = fma(xv.z, float(int(u1.z) - 128), acc.y);
			acc.y = fma(xv.w, float(int(u1.w) - 128), acc.y);
		}
	}

	acc.x += simd_shuffle_xor(acc.x, 2u);
	acc.x += simd_shuffle_xor(acc.x, 1u);
	acc.y += simd_shuffle_xor(acc.y, 2u);
	acc.y += simd_shuffle_xor(acc.y, 1u);
	if (n_sg == 1u) {
		if (cg == 0u) {
			const uint r0 = row0 + local_r;
			const uint r1 = r0 + 8u;
			float v0 = (kind == FITQ_KIND_PACKED)
					   ? ((acc.x * unit_f32) * float(s_row[r0]))
					   : (acc.x * float(s_row[r0]));
			float v1 = (kind == FITQ_KIND_PACKED)
					   ? ((acc.y * unit_f32) * float(s_row[r1]))
					   : (acc.y * float(s_row[r1]));
			if (add_bias_now != 0u) {
				v0 += bias[r0];
				v1 += bias[r1];
			}
			out_ptr[out_row0 + local_r]      = v0;
			out_ptr[out_row0 + local_r + 8u] = v1;
		}
		return;
	}

	if (cg == 0u) {
		sh_acc[(sg << 4) | local_r]        = acc.x;
		sh_acc[(sg << 4) | (local_r + 8u)] = acc.y;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (tid < 16u) {
		float sum = sh_acc[tid];
		for (uint s = 1u; s < n_sg; s++)
			sum += sh_acc[(s << 4) | tid];
		const uint r = row0 + tid;
		float      v = (kind == FITQ_KIND_PACKED)
				       ? ((sum * unit_f32) * float(s_row[r]))
				       : (sum * float(s_row[r]));
		if (add_bias_now != 0u)
			v += bias[r];
		out_ptr[out_row0 + tid] = v;
	}
}

inline float fitq_dot_row_sg(device const uchar *W,
			     device const half  *s_row,
			     device const float *x_rot,
			     uint                row,
			     uint                K,
			     uint                w_row_bytes,
			     uint                kind,
			     uint                code,
			     float               unit_f32,
			     uint                w_words,
			     uint                lane)
{
	const float sr = float(s_row[row]);
	if (kind == FITQ_KIND_PLAIN8 || kind == FITQ_KIND_INT8ROW) {
		device const uchar *rp = W + ulong(row) * ulong(w_row_bytes);
		float acc = 0.0f;
		if ((w_row_bytes & 3u) == 0u && (K & 3u) == 0u) {
			device const uchar4 *rp4 = (device const uchar4 *)rp;
			const uint n4 = K >> 2;
			for (uint g = lane; g < n4; g += 32u) {
				const uchar4 u4 = rp4[g];
				const uint   k  = g << 2;
				acc = fma(x_rot[k + 0u], float(int(u4.x) - 128), acc);
				acc = fma(x_rot[k + 1u], float(int(u4.y) - 128), acc);
				acc = fma(x_rot[k + 2u], float(int(u4.z) - 128), acc);
				acc = fma(x_rot[k + 3u], float(int(u4.w) - 128), acc);
			}
		} else {
			for (uint k = lane * 4u; k < K; k += 128u) {
				if (k + 3u < K) {
					acc = fma(x_rot[k + 0u], float(int(rp[k + 0u]) - 128), acc);
					acc = fma(x_rot[k + 1u], float(int(rp[k + 1u]) - 128), acc);
					acc = fma(x_rot[k + 2u], float(int(rp[k + 2u]) - 128), acc);
					acc = fma(x_rot[k + 3u], float(int(rp[k + 3u]) - 128), acc);
				} else {
					for (uint kk = k; kk < K; kk++)
						acc = fma(x_rot[kk], float(int(rp[kk]) - 128), acc);
				}
			}
		}
		return simd_sum(acc) * sr;
	}

	const float centre = fitq_centre_f32(code);
	if (kind == FITQ_KIND_PACKEDROW) {
		device const uint *rw = (device const uint *)(W + ulong(row) * ulong(w_row_bytes));
		const uint total_steps = K >> 2;
		float acc = 0.0f;
		for (uint g = lane; g < total_steps; g += 32u) {
			const uint k           = g << 2;
			const uint piece_idx   = k >> 8;
			const uint in_piece    = k & 255u;
			const uint piece_start = piece_idx << 8;
			const uint piece_vals  = min(256u, K - piece_start);
			device const uint *wp  = rw + ulong(piece_idx) * ulong(w_words);
			const uint step = in_piece >> 2;
			const uint qw   = (piece_vals == 256u)
						  ? fitq_decode_tile_step(wp, code, step)
						  : fitq_decode_ring_step(wp, code, piece_vals, step);
			acc = fma(x_rot[k + 0u], float(qw & 0xFFu)         - centre, acc);
			acc = fma(x_rot[k + 1u], float((qw >> 8) & 0xFFu)  - centre, acc);
			acc = fma(x_rot[k + 2u], float((qw >> 16) & 0xFFu) - centre, acc);
			acc = fma(x_rot[k + 3u], float((qw >> 24) & 0xFFu) - centre, acc);
		}
		return (simd_sum(acc) * unit_f32) * sr;
	}

	const uint tr = row >> 4;
	const uint lr = row & 15u;
	const uint n_ktiles = K >> 4;
	const uint total_steps = n_ktiles << 2;
	device const uchar *strip = W + ulong(tr) * ulong(w_row_bytes);
	float acc = 0.0f;
	for (uint g = lane; g < total_steps; g += 32u) {
		const uint jt   = g >> 2;
		const uint cg   = g & 3u;
		const uint step = (lr << 2) | cg;
		device const uint *tp = (device const uint *)(strip + ulong(jt) * ulong(w_words) * 4ul);
		const uint qw = fitq_decode_tile_step(tp, code, step);
		const uint k  = (jt << 4) + (cg << 2);
		acc = fma(x_rot[k + 0u], float(qw & 0xFFu)         - centre, acc);
		acc = fma(x_rot[k + 1u], float((qw >> 8) & 0xFFu)  - centre, acc);
		acc = fma(x_rot[k + 2u], float((qw >> 16) & 0xFFu) - centre, acc);
		acc = fma(x_rot[k + 3u], float((qw >> 24) & 0xFFu) - centre, acc);
	}
	return (simd_sum(acc) * unit_f32) * sr;
}

kernel void matmul_fitq_gemv(device const float           *X_rot     [[buffer(0)]],
			     device const uchar           *W         [[buffer(1)]],
			     device const half            *s_row     [[buffer(2)]],
			     device const uint            *out_signs [[buffer(3)]],
			     device const float           *bias      [[buffer(4)]],
			     device float                 *Y         [[buffer(5)]],
			     constant MetalFitqMatmulParams &p       [[buffer(6)]],
			     uint2 tgid                              [[threadgroup_position_in_grid]],
			     uint  sg                                [[simdgroup_index_in_threadgroup]],
			     uint  lane                              [[thread_index_in_simdgroup]],
			     uint2 tpg                               [[threads_per_threadgroup]])
{
	(void)out_signs;
	const uint tok = tgid.y;
	if (tok >= p.n_tokens)
		return;
	device const float *xrow = X_rot + ulong(tok) * ulong(p.K);
	device float       *yrow = Y + ulong(tok) * ulong(p.R);
	const uint add_bias_now  = (p.rot_out <= 1u) ? p.has_bias : 0u;

	threadgroup float sh_acc[64];
	if (p.kind == FITQ_KIND_PACKED && p.x_aligned16 != 0u) {
		const uint row0 = tgid.x * 16u;
		if (row0 >= p.R)
			return;
		fitq_dot_16rows_tg(W, s_row, xrow, yrow, bias, add_bias_now,
				   row0, row0, p.K, p.w_row_bytes,
				   p.kind, p.code, p.unit_f32, p.w_words, sg, tpg.x >> 5, lane, sh_acc);
		return;
	}

	const uint r = tgid.x * 4u + sg;
	if (r >= p.R)
		return;
	float v = fitq_dot_row_sg(W, s_row, xrow, r, p.K, p.w_row_bytes,
				  p.kind, p.code, p.unit_f32, p.w_words, lane);
	if (lane == 0u) {
		if (add_bias_now != 0u)
			v += bias[r];
		yrow[r] = v;
	}
}

/* -------------------------------------------------------------------------- */
/* 5. Metal 3.1 simdgroup_matrix prefill GEMM (reuses metal_mma.metal)        */
/*    Grid: (ceil(R / 64), ceil(n_tokens / 32), 1), Threads: (128, 1, 1)      */
/* -------------------------------------------------------------------------- */

kernel void matmul_fitq_mma(device const float           *X_rot [[buffer(0)]],
			    device const uchar           *W     [[buffer(1)]],
			    device const half            *s_row [[buffer(2)]],
			    device const float           *bias  [[buffer(3)]],
			    device float                 *Y     [[buffer(4)]],
			    constant MetalFitqMatmulParams &p   [[buffer(5)]],
			    uint2 tgid                          [[threadgroup_position_in_grid]],
			    uint  tid                           [[thread_index_in_threadgroup]],
			    uint  sg                            [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_C[MMA_SMEM_FLOATS];
	const uint n0 = tgid.x * MMA_BN;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;

	threadgroup half *sh_A = (threadgroup half *)sh_C;
	threadgroup half *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, X_rot, m0, k0, p.n_tokens, p.K, tid);
		fitq_load_b_tile<half, MMA_LD>(sh_B, W, s_row, n0, n_valid, k0, p.K,
					       p.w_row_bytes, p.kind, p.code, p.unit_f32, p.w_words, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	/* When rot_out > 1, bias is deferred to fitq_rotate_out epilogue. */
	const uint add_bias_now = (p.rot_out <= 1u) ? p.has_bias : 0u;
	metal_mma_epilogue_store(sh_C, Y, bias, add_bias_now, acc, m0, n0, p.n_tokens, p.R,
				 sg_m, sg_n, tid);
}

/* -------------------------------------------------------------------------- */
/* 6. MoE per-(token, slot) input rotation pre-pass (uniform & mixed experts) */
/*    Grid: (max_blocks, n_tokens * top_k, 1), Threads: (256, 1, 1)           */
/* -------------------------------------------------------------------------- */

kernel void fitq_rotate_in_moe(device const float              *X_in       [[buffer(0)]],
			       device const uchar              *W_exp      [[buffer(1)]],
			       device const uint               *sign_in    [[buffer(2)]],
			       device const int                *expert_ids [[buffer(3)]],
			       device float                    *X_rot      [[buffer(4)]],
			       constant MetalFitqMoeRotateParams &p        [[buffer(5)]],
			       threadgroup float                 *sh       [[threadgroup(0)]],
			       uint2 tgid                                  [[threadgroup_position_in_grid]],
			       uint2 ntg                                   [[threadgroups_per_grid]],
			       uint  tid                                   [[thread_index_in_threadgroup]],
			       uint2 tg_dim                                [[threads_per_threadgroup]])
{
	const uint tg_size  = tg_dim.x;
	const uint local_tk = tgid.y;
	if (local_tk >= p.n_tokens * p.top_k)
		return;
	const uint tok_local = local_tk / p.top_k;
	const uint slot      = local_tk - tok_local * p.top_k;
	const uint global_tk = (p.tok_offset + tok_local) * p.top_k + slot;
	const int  exp_id    = expert_ids[global_tk];
	if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
		return;
	const uint local_exp = uint(exp_id) - p.exp_start;

	uint flags = p.base_flags;
	if (p.is_mixed != 0u) {
		device const FitqDeviceExpertMeta *em =
			(device const FitqDeviceExpertMeta *)(W_exp + ulong(local_exp) * p.w_exp_stride);
		flags = em->flags;
	}
	const uint rot_in = 1u << ((flags >> 6) & 0xFu);
	device const float *xrow = (p.input_is_per_slot != 0u)
		? (X_in + ulong(global_tk) * ulong(p.K))
		: (X_in + ulong(p.tok_offset + tok_local) * ulong(p.K));
	device float *orow = X_rot + ulong(p.out_elem_offset) + ulong(local_tk) * ulong(p.K);

	if (rot_in <= 1u) {
		if (tgid.x == 0u) {
			for (uint i = tid; i < p.K; i += tg_size)
				orow[i] = xrow[i];
		}
		return;
	}

	device const uint *si = (device const uint *)((device const uchar *)sign_in +
						      ulong(local_exp) * p.si_exp_stride);
	if (rot_in <= 128u) {
		const uint n_chunks = (p.K + 127u) >> 7;
		const uint n_waves  = tg_size >> 5;
		const uint sg       = tid >> 5;
		const uint lane     = tid & 31u;
		for (uint c = tgid.x * n_waves + sg; c < n_chunks; c += ntg.x * n_waves) {
			const uint b0 = c << 7;
			float v[4];
			#pragma unroll
			for (uint i = 0u; i < 4u; i++) {
				const uint k = b0 + (lane << 2) + i;
				v[i] = (k < p.K) ? (xrow[k] * fitq_sign_bit(si, k)) : 0.0f;
			}
			fitq_simd_fwht_4(v, rot_in, lane);
			#pragma unroll
			for (uint i = 0u; i < 4u; i++) {
				const uint k = b0 + (lane << 2) + i;
				if (k < p.K)
					orow[k] = v[i];
			}
		}
		return;
	}

	const uint n_blocks = p.K / rot_in;
	for (uint blk_idx = tgid.x; blk_idx < n_blocks; blk_idx += ntg.x) {
		const uint b0 = blk_idx * rot_in;
		fitq_tg_fwht_large_store(sh, xrow, si, orow, b0, rot_in, 1u, tid, tg_size);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

/* -------------------------------------------------------------------------- */
/* 7. MoE gate+up SwiGLU (separate or fused_gate_up, uniform or mixed)        */
/*    Grid: (ceil(R / 128), n_tokens * top_k, 1), Threads: (32, 1, 1)         */
/* -------------------------------------------------------------------------- */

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

kernel void moe_gate_up_gemv_fitq(device const float          *X_rot      [[buffer(0)]],
				  device const uchar          *gate_w     [[buffer(1)]],
				  device const half           *gate_s     [[buffer(2)]],
				  device const uchar          *up_w       [[buffer(3)]],
				  device const half           *up_s       [[buffer(4)]],
				  device const int            *expert_ids [[buffer(5)]],
				  device float                *raw_out    [[buffer(6)]],
				  constant MetalFitqMoeParams &p          [[buffer(7)]],
				  uint2 tgid                              [[threadgroup_position_in_grid]],
				  uint  sg                                [[simdgroup_index_in_threadgroup]],
				  uint  lane                              [[thread_index_in_simdgroup]],
				  uint2 tpg                               [[threads_per_threadgroup]])
{
	const uint local_tk = tgid.y;
	if (local_tk >= p.n_tokens * p.top_k)
		return;
	const uint row0 = tgid.x * 16u;
	const uint total_rows = 2u * p.R;
	if (row0 >= total_rows)
		return;
	const uint tok_local = local_tk / p.top_k;
	const uint slot      = local_tk - tok_local * p.top_k;
	const uint global_tk = (p.tok_offset + tok_local) * p.top_k + slot;
	const int  exp_id    = expert_ids[global_tk];
	if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
		return;
	const uint local_exp = uint(exp_id) - p.exp_start;

	const bool use_up = (p.fused_gate_up == 0u) && (row0 >= p.R);
	const uint mat_row0 = use_up ? (row0 - p.R) : row0;
	device const float *xrow = (p.x_is_per_token != 0u)
		? (X_rot + ulong(p.tok_offset + tok_local) * ulong(p.K))
		: (use_up ? (X_rot + ulong(p.up_x_elem_offset) + ulong(local_tk) * ulong(p.K))
			  : (X_rot + ulong(local_tk) * ulong(p.K)));

	device const uchar *ew = nullptr;
	uint ek = 0u, ec = 0u, ero = 1u, erb = 0u, eww = 0u;
	float eunit = 1.0f;
	device const half *es = nullptr;
	if (!use_up) {
		fitq_resolve_expert(gate_w, p.g_w_stride, local_exp, p.g_flags,
				    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
				    ew, ek, ec, ero, erb, eww, eunit);
		es = (device const half *)((device const uchar *)gate_s + ulong(local_exp) * p.g_s_stride);
	} else {
		fitq_resolve_expert(up_w, p.u_w_stride, local_exp, p.u_flags,
				    p.u_w_row_bytes, p.u_w_words, p.u_unit_f32, p.K,
				    ew, ek, ec, ero, erb, eww, eunit);
		es = (device const half *)((device const uchar *)up_s + ulong(local_exp) * p.u_s_stride);
	}
	threadgroup float sh_acc[64];
	device float *dst_row = raw_out + ulong(local_tk) * ulong(total_rows);
	fitq_dot_16rows_tg(ew, es, xrow, dst_row, dst_row, 0u,
			   mat_row0, row0, p.K, erb, ek, ec, eunit, eww, sg, tpg.x >> 5, lane, sh_acc);
}

/* -------------------------------------------------------------------------- */
/* 7b. L2-resident MoE gate+up rot_out + SwiGLU epilogue                      */
/*     Grid: (ceil(R / 128), n_tokens * top_k, 1), Threads: (32, 1, 1)        */
/* -------------------------------------------------------------------------- */

kernel void moe_gate_up_swiglu_fitq(device const float          *raw_in     [[buffer(0)]],
				    device const uchar          *gate_w     [[buffer(1)]],
				    device const half           *gate_s     [[buffer(2)]],
				    device const uint           *gate_so    [[buffer(3)]],
				    device const uchar          *up_w       [[buffer(4)]],
				    device const half           *up_s       [[buffer(5)]],
				    device const uint           *up_so      [[buffer(6)]],
				    device const int            *expert_ids [[buffer(7)]],
				    device float                *moe_act    [[buffer(8)]],
				    constant MetalFitqMoeParams &p          [[buffer(9)]],
				    uint2 tgid                              [[threadgroup_position_in_grid]],
				    uint  lane                              [[thread_index_in_simdgroup]])
{
	(void)gate_s;
	(void)up_s;
	const uint local_tk = tgid.y;
	if (local_tk >= p.n_tokens * p.top_k)
		return;
	const uint tok_local = local_tk / p.top_k;
	const uint slot      = local_tk - tok_local * p.top_k;
	const uint global_tk = (p.tok_offset + tok_local) * p.top_k + slot;
	const int  exp_id    = expert_ids[global_tk];
	if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
		return;
	const uint local_exp = uint(exp_id) - p.exp_start;

	const uint b0 = tgid.x * 128u;
	if (b0 >= p.R)
		return;

	device const uchar *gw = nullptr;
	uint gk = 0u, gc = 0u, gro = 1u, grb = 0u, gww = 0u;
	float gunit = 1.0f;
	fitq_resolve_expert(gate_w, p.g_w_stride, local_exp, p.g_flags,
			    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
			    gw, gk, gc, gro, grb, gww, gunit);
	device const uint *gso = (device const uint *)((device const uchar *)gate_so + ulong(local_exp) * p.g_so_stride);

	uint uro = gro;
	device const uint *uso = gso;
	if (p.fused_gate_up == 0u) {
		device const uchar *uw = nullptr;
		uint uk = 0u, uc = 0u, urb = 0u, uww = 0u;
		float uunit = 1.0f;
		fitq_resolve_expert(up_w, p.u_w_stride, local_exp, p.u_flags,
				    p.u_w_row_bytes, p.u_w_words, p.u_unit_f32, p.K,
				    uw, uk, uc, uro, urb, uww, uunit);
		uso = (device const uint *)((device const uchar *)up_so + ulong(local_exp) * p.u_so_stride);
	}

	const uint total_rows = 2u * p.R;
	device const float *raw_row = raw_in + ulong(local_tk) * ulong(total_rows);
	const uint up_row_off = (p.fused_gate_up != 0u) ? p.R : 0u;
	const uint up_delta   = (p.fused_gate_up != 0u && uro > 1u) ? (up_row_off & (uro - 1u)) : 0u;

	if (up_delta == 0u) {
		float vg[4], vu[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			vg[i] = (r < p.R) ? raw_row[r] : 0.0f;
			vu[i] = (r < p.R) ? raw_row[p.R + r] : 0.0f;
		}
		fitq_simd_rot_out_128(vg, gso, b0, p.R, gro, lane);
		fitq_simd_rot_out_128(vu, uso, up_row_off + b0,
				      (p.fused_gate_up != 0u) ? total_rows : p.R, uro, lane);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			if (r < p.R)
				moe_act[ulong(global_tk) * ulong(p.R) + ulong(r)] = silu_f32(vg[i]) * vu[i];
		}
		return;
	}

	/* Fused gate_up where rot_out crosses the gate/up boundary (R % rot_out != 0) */
	float vg[4], u0[4], u1[4];
	const uint u_aligned = (up_row_off + b0) & ~(uro - 1u);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint rg = b0 + (lane << 2) + i;
		const uint r0 = u_aligned + (lane << 2) + i;
		const uint r1 = u_aligned + 128u + (lane << 2) + i;
		vg[i] = (rg < total_rows) ? raw_row[rg] : 0.0f;
		u0[i] = (r0 < total_rows) ? raw_row[r0] : 0.0f;
		u1[i] = (r1 < total_rows) ? raw_row[r1] : 0.0f;
	}
	fitq_simd_rot_out_128(vg, gso, b0, total_rows, gro, lane);
	fitq_simd_rot_out_128(u0, uso, u_aligned, total_rows, uro, lane);
	fitq_simd_rot_out_128(u1, uso, u_aligned + 128u, total_rows, uro, lane);

	threadgroup float sh_u[256];
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		sh_u[(lane << 2) + i]        = u0[i];
		sh_u[128u + (lane << 2) + i] = u1[i];
	}
	simdgroup_barrier(mem_flags::mem_threadgroup);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint r = b0 + (lane << 2) + i;
		if (r < p.R)
			moe_act[ulong(global_tk) * ulong(p.R) + ulong(r)] =
				silu_f32(vg[i]) * sh_u[up_delta + (lane << 2) + i];
	}
}

/* -------------------------------------------------------------------------- */
/* 8a. High-occupancy parallel MoE down GEMV -> raw_out[local_tk, d_model]    */
/*     Grid: (R / 16, n_tokens * top_k, 1), Threads: (32 or 128, 1, 1)        */
/* -------------------------------------------------------------------------- */

kernel void moe_down_gemv_fitq(device const float          *act_rot    [[buffer(0)]],
			       device const uchar          *down_w     [[buffer(1)]],
			       device const half           *down_s     [[buffer(2)]],
			       device const int            *expert_ids [[buffer(3)]],
			       device float                *raw_out    [[buffer(4)]],
			       constant MetalFitqMoeParams &p          [[buffer(5)]],
			       uint2 tgid                              [[threadgroup_position_in_grid]],
			       uint  sg                                [[simdgroup_index_in_threadgroup]],
			       uint  lane                              [[thread_index_in_simdgroup]],
			       uint2 tpg                               [[threads_per_threadgroup]])
{
	const uint local_tk = tgid.y;
	if (local_tk >= p.n_tokens * p.top_k)
		return;
	const uint row0 = tgid.x * 16u;
	if (row0 >= p.R)
		return;
	const uint tok_local = local_tk / p.top_k;
	const uint slot      = local_tk - tok_local * p.top_k;
	const uint global_tk = (p.tok_offset + tok_local) * p.top_k + slot;
	const int  exp_id    = expert_ids[global_tk];
	if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
		return;
	const uint local_exp = uint(exp_id) - p.exp_start;

	device const float *xrow = act_rot + ulong((p.x_is_per_token != 0u) ? global_tk : local_tk) * ulong(p.K);
	device const uchar *dw = nullptr;
	uint dk = 0u, dc = 0u, dro = 1u, drb = 0u, dww = 0u;
	float dunit = 1.0f;
	fitq_resolve_expert(down_w, p.g_w_stride, local_exp, p.g_flags,
			    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
			    dw, dk, dc, dro, drb, dww, dunit);
	device const half *ds = (device const half *)((device const uchar *)down_s + ulong(local_exp) * p.g_s_stride);
	threadgroup float sh_acc[64];
	device float *dst_row = raw_out + ulong(local_tk) * ulong(p.R);
	fitq_dot_16rows_tg(dw, ds, xrow, dst_row, dst_row, 0u,
			   row0, row0, p.K, drb, dk, dc, dunit, dww, sg, tpg.x >> 5, lane, sh_acc);
}

/* -------------------------------------------------------------------------- */
/* 8b. L2-resident MoE down rot_out + atomic-free weighted reduction          */
/*     Grid: (ceil(R / 128), n_tokens, 1), Threads: (32, 1, 1)                */
/* -------------------------------------------------------------------------- */

kernel void moe_down_weighted_reduce_fitq(device const float          *raw_in         [[buffer(0)]],
					  device const uchar          *down_w         [[buffer(1)]],
					  device const half           *down_s         [[buffer(2)]],
					  device const uint           *down_so        [[buffer(3)]],
					  device const int            *expert_ids     [[buffer(4)]],
					  device const float          *expert_weights [[buffer(5)]],
					  device float                *out_buf        [[buffer(6)]],
					  constant MetalFitqMoeParams &p              [[buffer(7)]],
					  uint2 tgid                                  [[threadgroup_position_in_grid]],
					  uint  lane                                  [[thread_index_in_simdgroup]])
{
	(void)down_s;
	const uint tok_local = tgid.y;
	if (tok_local >= p.n_tokens)
		return;
	const uint b0 = tgid.x * 128u;
	if (b0 >= p.R)
		return;

	float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	const uint tok_global = p.tok_offset + tok_local;

	for (uint slot = 0u; slot < p.top_k; slot++) {
		const uint global_tk = tok_global * p.top_k + slot;
		const int  exp_id    = expert_ids[global_tk];
		if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
			continue;
		const uint local_exp = uint(exp_id) - p.exp_start;
		const uint local_tk  = tok_local * p.top_k + slot;

		uint dro = 1u;
		if ((p.g_flags & FITQ_FLAG_MIXED_EXP) != 0u) {
			device const FitqDeviceExpertMeta *em =
				(device const FitqDeviceExpertMeta *)(down_w + ulong(local_exp) * p.g_w_stride);
			dro = 1u << ((em->flags >> 10) & 0x7u);
		} else {
			dro = 1u << ((p.g_flags >> 10) & 0x7u);
		}
		device const uint  *dso     = (device const uint *)((device const uchar *)down_so + ulong(local_exp) * p.g_so_stride);
		device const float *raw_row = raw_in + ulong(local_tk) * ulong(p.R);
		float v[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			v[i] = (r < p.R) ? raw_row[r] : 0.0f;
		}
		fitq_simd_rot_out_128(v, dso, b0, p.R, dro, lane);
		const float ew = expert_weights[global_tk];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++)
			accum[i] = fma(ew, v[i], accum[i]);
	}

	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint r = b0 + (lane << 2) + i;
		if (r < p.R)
			out_buf[ulong(tok_global) * ulong(p.R) + ulong(r)] = accum[i];
	}
}

/* -------------------------------------------------------------------------- */
/* 9. Token-grouped MoE prefill (uniform & mixed-code experts, indirect grid) */
/*    - fitq_rotate_in_grouped:               rotates sorted rows per tile    */
/*    - moe_grouped_gate_up_fitq_mma:         Metal 3.1 32x64 raw gate & up   */
/*    - moe_grouped_gate_up_swiglu_epilogue_fitq: in-place rot_out + SwiGLU   */
/*    - moe_grouped_down_fitq_mma:            Metal 3.1 32x64 raw down        */
/*    - fitq_rotate_out_grouped:              in-place rot_out for down       */
/* -------------------------------------------------------------------------- */

kernel void fitq_rotate_in_grouped(device const float              *sorted_x [[buffer(0)]],
				   device const uchar              *W_exp    [[buffer(1)]],
				   device const uint               *sign_in  [[buffer(2)]],
				   device const MetalMoeTileDesc   *tile_map [[buffer(3)]],
				   device float                    *X_rot    [[buffer(4)]],
				   constant MetalFitqMoeRotateParams &p      [[buffer(5)]],
				   threadgroup float                 *sh     [[threadgroup(0)]],
				   uint2 tgid                                [[threadgroup_position_in_grid]],
				   uint2 ntg                                 [[threadgroups_per_grid]],
				   uint  tid                                 [[thread_index_in_threadgroup]],
				   uint2 tg_dim                              [[threads_per_threadgroup]])
{
	const uint tg_size = tg_dim.x;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u || tgid.x >= td.m_len)
		return;

	uint flags = p.base_flags;
	if (p.is_mixed != 0u) {
		device const FitqDeviceExpertMeta *em =
			(device const FitqDeviceExpertMeta *)(W_exp + ulong(td.local_exp) * p.w_exp_stride);
		flags = em->flags;
	}
	const uint rot_in = 1u << ((flags >> 6) & 0xFu);
	device const uint *si = (device const uint *)((device const uchar *)sign_in +
						      ulong(td.local_exp) * p.si_exp_stride);

	const uint n_waves = tg_size >> 5;
	const uint sg      = tid >> 5;
	const uint lane    = tid & 31u;
	for (uint row = tgid.x; row < td.m_len; row += ntg.x) {
		const uint m = td.m_start + row;
		device const float *xrow = sorted_x + ulong(m) * ulong(p.K);
		device float       *orow = X_rot + ulong(p.out_elem_offset) + ulong(m) * ulong(p.K);
		if (rot_in <= 1u) {
			for (uint i = tid; i < p.K; i += tg_size)
				orow[i] = xrow[i];
			continue;
		}
		if (rot_in <= 128u) {
			const uint n_chunks = (p.K + 127u) >> 7;
			for (uint c = sg; c < n_chunks; c += n_waves) {
				const uint b0 = c << 7;
				float v[4];
				#pragma unroll
				for (uint i = 0u; i < 4u; i++) {
					const uint k = b0 + (lane << 2) + i;
					v[i] = (k < p.K) ? (xrow[k] * fitq_sign_bit(si, k)) : 0.0f;
				}
				fitq_simd_fwht_4(v, rot_in, lane);
				#pragma unroll
				for (uint i = 0u; i < 4u; i++) {
					const uint k = b0 + (lane << 2) + i;
					if (k < p.K)
						orow[k] = v[i];
				}
			}
			continue;
		}
		for (uint b0 = 0u; b0 < p.K; b0 += rot_in) {
			fitq_tg_fwht_large_store(sh, xrow, si, orow, b0, rot_in, 1u, tid, tg_size);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	}
}

kernel void moe_grouped_gate_up_fitq_mma(device const float            *X_rot    [[buffer(0)]],
					 device const uchar            *gate_w   [[buffer(1)]],
					 device const half             *gate_s   [[buffer(2)]],
					 device const uchar            *up_w     [[buffer(3)]],
					 device const half             *up_s     [[buffer(4)]],
					 device const MetalMoeTileDesc *tile_map [[buffer(5)]],
					 device float                  *raw_gate [[buffer(6)]],
					 device float                  *raw_up   [[buffer(7)]],
					 constant MetalFitqMoeParams   &p        [[buffer(8)]],
					 uint2 tgid                              [[threadgroup_position_in_grid]],
					 uint  tid                               [[thread_index_in_threadgroup]],
					 uint  sg                                [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_C[MMA_SMEM_GATE_UP_FLOATS];
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u)
		return;

	device const uchar *gw = nullptr, *uw = nullptr;
	uint gk = 0u, gc = 0u, gro = 1u, grb = 0u, gww = 0u;
	uint uk = 0u, uc = 0u, uro = 1u, urb = 0u, uww = 0u;
	float gunit = 1.0f, uunit = 1.0f;
	fitq_resolve_expert(gate_w, p.g_w_stride, td.local_exp, p.g_flags,
			    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
			    gw, gk, gc, gro, grb, gww, gunit);
	device const half *gs = (device const half *)((device const uchar *)gate_s +
						      ulong(td.local_exp) * p.g_s_stride);
	device const half *us = gs;
	if (p.fused_gate_up != 0u) {
		uw = gw; uk = gk; uc = gc; uro = gro; urb = grb; uww = gww; uunit = gunit;
	} else {
		fitq_resolve_expert(up_w, p.u_w_stride, td.local_exp, p.u_flags,
				    p.u_w_row_bytes, p.u_w_words, p.u_unit_f32, p.K,
				    uw, uk, uc, uro, urb, uww, uunit);
		us = (device const half *)((device const uchar *)up_s +
					   ulong(td.local_exp) * p.u_s_stride);
	}

	threadgroup half *sh_A  = (threadgroup half *)sh_C;
	threadgroup half *sh_Bg = sh_A + MMA_BM * MMA_LD;
	threadgroup half *sh_Bu = sh_Bg + MMA_BN * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	const uint ur0     = (p.fused_gate_up != 0u) ? (p.R + n0) : n0;
	device const float *Xg = X_rot + ulong(td.m_start) * ulong(p.K);
	device const float *Xu = X_rot + ulong(p.up_x_elem_offset) + ulong(td.m_start) * ulong(p.K);

	simdgroup_float8x8 acc_g[2][4];
	simdgroup_float8x8 acc_u[2][4];
	metal_mma_zero_acc(acc_g);
	metal_mma_zero_acc(acc_u);

	if (p.up_x_elem_offset == 0u) {
		for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
			metal_mma_load_a_tile<half>(sh_A, Xg, 0u, k0, td.m_len, p.K, tid);
			fitq_load_b_tile<half, MMA_LD>(sh_Bg, gw, gs, n0, n_valid, k0, p.K,
						       grb, gk, gc, gunit, gww, tid);
			fitq_load_b_tile<half, MMA_LD>(sh_Bu, uw, us, ur0, n_valid, k0, p.K,
						       urb, uk, uc, uunit, uww, tid);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_kstep2<half>(sh_A, sh_Bg, sh_Bu, acc_g, acc_u, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	} else {
		for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
			metal_mma_load_a_tile<half>(sh_A, Xg, 0u, k0, td.m_len, p.K, tid);
			fitq_load_b_tile<half, MMA_LD>(sh_Bg, gw, gs, n0, n_valid, k0, p.K,
						       grb, gk, gc, gunit, gww, tid);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_kstep<half>(sh_A, sh_Bg, acc_g, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_load_a_tile<half>(sh_A, Xu, 0u, k0, td.m_len, p.K, tid);
			fitq_load_b_tile<half, MMA_LD>(sh_Bu, uw, us, ur0, n_valid, k0, p.K,
						       urb, uk, uc, uunit, uww, tid);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_kstep<half>(sh_A, sh_Bu, acc_u, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	}

	device float *dst_g = raw_gate + ulong(td.m_start) * ulong(p.R);
	const bool fuse_swiglu = (p.up_x_elem_offset == 0u) &&
				 ((p.g_flags & FITQ_FLAG_MIXED_EXP) == 0u) &&
				 ((p.u_flags & FITQ_FLAG_MIXED_EXP) == 0u) &&
				 (gro <= 1u) && (uro <= 1u);
	if (fuse_swiglu) {
		metal_mma_epilogue_swiglu_store(sh_C, dst_g, acc_g, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
		return;
	}
	device float *dst_u = raw_up + ulong(td.m_start) * ulong(p.R);
	metal_mma_epilogue_store(sh_C, dst_g, dst_g, 0u, acc_g, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	metal_mma_epilogue_store(sh_C, dst_u, dst_u, 0u, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

kernel void moe_grouped_gate_up_swiglu_epilogue_fitq(device float                  *sorted_act [[buffer(0)]],
						     device const float            *raw_up     [[buffer(1)]],
						     device const uchar            *gate_w     [[buffer(2)]],
						     device const uint             *gate_so    [[buffer(3)]],
						     device const uchar            *up_w       [[buffer(4)]],
						     device const uint             *up_so      [[buffer(5)]],
						     device const MetalMoeTileDesc *tile_map   [[buffer(6)]],
						     constant MetalFitqMoeParams   &p          [[buffer(7)]],
						     uint2 tgid                                [[threadgroup_position_in_grid]],
						     uint  tid                                 [[thread_index_in_threadgroup]])
{
	if ((tgid.x & 1u) != 0u)
		return;
	const uint b0 = tgid.x * 64u;
	if (b0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u)
		return;

	device const uchar *gw = nullptr;
	uint gk = 0u, gc = 0u, gro = 1u, grb = 0u, gww = 0u;
	float gunit = 1.0f;
	fitq_resolve_expert(gate_w, p.g_w_stride, td.local_exp, p.g_flags,
			    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
			    gw, gk, gc, gro, grb, gww, gunit);
	device const uint *gso = (device const uint *)((device const uchar *)gate_so +
						       ulong(td.local_exp) * p.g_so_stride);
	uint uro = gro;
	device const uint *uso = gso;
	if (p.fused_gate_up == 0u) {
		device const uchar *uw = nullptr;
		uint uk = 0u, uc = 0u, urb = 0u, uww = 0u;
		float uunit = 1.0f;
		fitq_resolve_expert(up_w, p.u_w_stride, td.local_exp, p.u_flags,
				    p.u_w_row_bytes, p.u_w_words, p.u_unit_f32, p.K,
				    uw, uk, uc, uro, urb, uww, uunit);
		uso = (device const uint *)((device const uchar *)up_so +
					    ulong(td.local_exp) * p.u_so_stride);
	}

	const uint u_sign_base  = (p.fused_gate_up != 0u) ? (p.R + b0) : b0;
	const uint u_total_rows = (p.fused_gate_up != 0u) ? (2u * p.R) : p.R;
	const uint sg           = tid >> 5;
	const uint lane         = tid & 31u;

	for (uint row = sg; row < td.m_len; row += 4u) {
		const ulong row_off = ulong(td.m_start + row) * ulong(p.R);
		float vg[4], vu[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			vg[i] = (r < p.R) ? sorted_act[row_off + ulong(r)] : 0.0f;
			vu[i] = (r < p.R) ? raw_up[row_off + ulong(r)] : 0.0f;
		}
		fitq_simd_rot_out_128(vg, gso, b0, p.R, gro, lane);
		fitq_simd_rot_out_128(vu, uso, u_sign_base, u_total_rows, uro, lane);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			if (r < p.R)
				sorted_act[row_off + ulong(r)] = silu_f32(vg[i]) * vu[i];
		}
	}
}

kernel void moe_grouped_down_fitq_mma(device const float            *act_rot    [[buffer(0)]],
				      device const uchar            *down_w     [[buffer(1)]],
				      device const half             *down_s     [[buffer(2)]],
				      device const MetalMoeTileDesc *tile_map   [[buffer(3)]],
				      device float                  *sorted_out [[buffer(4)]],
				      constant MetalFitqMoeParams   &p          [[buffer(5)]],
				      uint2 tgid                                [[threadgroup_position_in_grid]],
				      uint  tid                                 [[thread_index_in_threadgroup]],
				      uint  sg                                  [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_C[MMA_SMEM_FLOATS];
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u)
		return;

	device const uchar *dw = nullptr;
	uint dk = 0u, dc = 0u, dro = 1u, drb = 0u, dww = 0u;
	float dunit = 1.0f;
	fitq_resolve_expert(down_w, p.g_w_stride, td.local_exp, p.g_flags,
			    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
			    dw, dk, dc, dro, drb, dww, dunit);
	device const half *ds = (device const half *)((device const uchar *)down_s +
						      ulong(td.local_exp) * p.g_s_stride);

	threadgroup half *sh_A = (threadgroup half *)sh_C;
	threadgroup half *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *Xa = act_rot + ulong(td.m_start) * ulong(p.K);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, Xa, 0u, k0, td.m_len, p.K, tid);
		fitq_load_b_tile<half, MMA_LD>(sh_B, dw, ds, n0, n_valid, k0, p.K,
					       drb, dk, dc, dunit, dww, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	device float *dst = sorted_out + ulong(td.m_start) * ulong(p.R);
	metal_mma_epilogue_store(sh_C, dst, dst, 0u, acc, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

kernel void fitq_rotate_out_grouped(device float                  *sorted_out [[buffer(0)]],
				    device const uchar            *down_w     [[buffer(1)]],
				    device const uint             *down_so    [[buffer(2)]],
				    device const MetalMoeTileDesc *tile_map   [[buffer(3)]],
				    constant MetalFitqMoeParams   &p          [[buffer(4)]],
				    uint2 tgid                                [[threadgroup_position_in_grid]],
				    uint  tid                                 [[thread_index_in_threadgroup]])
{
	if ((tgid.x & 1u) != 0u)
		return;
	const uint b0 = tgid.x * 64u;
	if (b0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u)
		return;

	device const uchar *dw = nullptr;
	uint dk = 0u, dc = 0u, dro = 1u, drb = 0u, dww = 0u;
	float dunit = 1.0f;
	fitq_resolve_expert(down_w, p.g_w_stride, td.local_exp, p.g_flags,
			    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
			    dw, dk, dc, dro, drb, dww, dunit);
	if (dro <= 1u)
		return;
	device const uint *dso = (device const uint *)((device const uchar *)down_so +
						       ulong(td.local_exp) * p.g_so_stride);

	const uint sg   = tid >> 5;
	const uint lane = tid & 31u;
	for (uint row = sg; row < td.m_len; row += 4u) {
		const ulong row_off = ulong(td.m_start + row) * ulong(p.R);
		float v[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			v[i] = (r < p.R) ? sorted_out[row_off + ulong(r)] : 0.0f;
		}
		fitq_simd_rot_out_128(v, dso, b0, p.R, dro, lane);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			if (r < p.R)
				sorted_out[row_off + ulong(r)] = v[i];
		}
	}
}

#endif /* !CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_FITQ_METAL */
