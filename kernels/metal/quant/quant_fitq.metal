/*
 * Cinder: kernels/metal/quant/quant_fitq.metal
 *
 * The FITQ decode is derived from the FITQ FORMAT.md section 6.6 reference decoder, Copyright 2026 Morrowmake,
 * Apache-2.0; modified (re-expressed as Metal kernels). See THIRD_PARTY_LICENSES.md section 4.
 *
 * Shared FITQ v1.0 (WeightFormat::Fitq) decoder includes and cooperative
 * [64 x 32] B-tile loader (Metal 3.1 MMA + Metal 4 CINDER_METAL4_COMPANION).
 * Metal 3.1 compute kernels live in sibling quant_fitq_*.metal modules
 * included directly by metal_ops.metal.
 */
#ifndef CINDER_ENGINE_QUANT_FITQ_METAL
#define CINDER_ENGINE_QUANT_FITQ_METAL

#include "metal/quant/fitq_decode_swar.metal"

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
			const uint qw = fitq_swar_syav(x, syav_k);
			const float sc = unit_f32 * float(s_row[row_first + rr]);
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = fitq_dequant_u8x4_half4(qw, sc, -centre * sc);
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
			const uint cv = fitq_swar_q2_coarse(x, k0_c);
			const uint fv = (tp[fi] >> fsh) & 0x03030303u;
			const uint qw = cv + (fv << 2);
			const float sc = unit_f32 * float(s_row[row_first + rr]);
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = fitq_dequant_u8x4_half4(qw, sc, -centre * sc);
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
			const uint cv = fitq_swar_q3_coarse(x, k0_c, k1_c);
			const uint fv = (tp[fi] >> fsh) & 0x03030303u;
			const uint qw = cv + (fv << 2);
			const float sc = unit_f32 * float(s_row[row_first + rr]);
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = fitq_dequant_u8x4_half4(qw, sc, -centre * sc);
		}
		return;
	}

	if (CODE == FITQ_CODE_T5) {
		const FitqT5FinePlan fp = fitq_t5_fine_plan(step);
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
			const uint cv = fitq_swar_q3_coarse(x, k0_c, k1_c);
			uint       fv = (tp[fp.fi0] >> fp.sh0) & fp.m0;
			if (fp.two_words)
				fv |= (tp[fp.fi1] >> fp.sh1) & fp.m1;
			const uint qw = (cv << 2) + 7u * fv;
			const float sc = unit_f32 * float(s_row[row_first + rr]);
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = fitq_dequant_u8x4_half4(qw, sc, -centre * sc);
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
		const uint cv = fitq_swar_q3_coarse(x, k0_c, k1_c);
		const uint fv = (tp[fi] >> fsh) & 0x0F0F0F0Fu;
		const uint qw = (cv << 2) + 3u * fv;
		const float sc = unit_f32 * float(s_row[row_first + rr]);
		*(threadgroup half4 *)(sh_B + rr * LD + c0) = fitq_dequant_u8x4_half4(qw, sc, -centre * sc);
	}
}

template <uint LD>
inline void fitq_load_b_tile(threadgroup half   *sh_B,
			     device const uchar *W,
			     device const half  *s_row,
			     uint                row_first,
			     uint                n_valid,
			     uint                k0,
			     uint                K,
			     uint                w_row_bytes,
			     uint                kind,
			     uint                code,
			     float               unit_f32,
			     uint                w_words,
			     uint                tid)
{
	if (kind == FITQ_KIND_PACKED && (row_first & 15u) == 0u) {
		switch (code) {
		case FITQ_CODE_T2:   fitq_load_b_tile_packed<LD, FITQ_CODE_T2>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid);   return;
		case FITQ_CODE_T2P5: fitq_load_b_tile_packed<LD, FITQ_CODE_T2P5>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid); return;
		case FITQ_CODE_T3:   fitq_load_b_tile_packed<LD, FITQ_CODE_T3>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid);   return;
		case FITQ_CODE_T3P5: fitq_load_b_tile_packed<LD, FITQ_CODE_T3P5>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid); return;
		case FITQ_CODE_T4:   fitq_load_b_tile_packed<LD, FITQ_CODE_T4>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid);   return;
		case FITQ_CODE_T5:   fitq_load_b_tile_packed<LD, FITQ_CODE_T5>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid);   return;
		default:             fitq_load_b_tile_packed<LD, FITQ_CODE_T6>(sh_B, W, s_row, row_first, n_valid, k0, K, w_row_bytes, unit_f32, tid);   return;
		}
	}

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
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = half4(0.0h);
			continue;
		}
		const float sr = float(s_row[r]);
		if (kind == FITQ_KIND_PLAIN8 || kind == FITQ_KIND_INT8ROW) {
			device const uchar *rp = W + ulong(r) * ulong(w_row_bytes) + ulong(k);
			sh_B[rr * LD + c0 + 0u] = (k + 0u < K) ? half(sr * float(int(rp[0]) - 128)) : half(0.0h);
			sh_B[rr * LD + c0 + 1u] = (k + 1u < K) ? half(sr * float(int(rp[1]) - 128)) : half(0.0h);
			sh_B[rr * LD + c0 + 2u] = (k + 2u < K) ? half(sr * float(int(rp[2]) - 128)) : half(0.0h);
			sh_B[rr * LD + c0 + 3u] = (k + 3u < K) ? half(sr * float(int(rp[3]) - 128)) : half(0.0h);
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
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = fitq_dequant_u8x4_half4(qw, sc, -centre * sc);
		} else {
			const uint tr = r >> 4;
			const uint lr = r & 15u;
			const uint jt = k >> 4;
			const uint step = (lr << 2) | (cg & 3u);
			device const uint *tp = (device const uint *)(W + ulong(tr) * ulong(w_row_bytes) +
								      ulong(jt) * ulong(w_words) * 4ul);
			const uint qw = fitq_decode_tile_step(tp, code, step);
			const float sc = unit_f32 * sr;
			*(threadgroup half4 *)(sh_B + rr * LD + c0) = fitq_dequant_u8x4_half4(qw, sc, -centre * sc);
		}
	}
}

#ifndef CINDER_METAL4_COMPANION
#include "metal/quant/fitq_decode_fwht.metal"
#endif /* !CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_FITQ_METAL */
