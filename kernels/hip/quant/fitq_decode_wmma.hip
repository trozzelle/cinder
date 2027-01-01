/*
 * Cinder: kernels/hip/quant/fitq_decode_wmma.hip
 *
 * Shared RDNA 4 (gfx1201) 64x32 FITQ WMMA B-tile loaders (FP16 & INT8)
 * and INT8 zero-point correction epilogue (uses hip_wmma.hip).
 */
#ifndef CINDER_FITQ_DECODE_WMMA_HIP
#define CINDER_FITQ_DECODE_WMMA_HIP

#include "hip/core/hip_common.hip"

__device__ __forceinline__ void fitq_store_u8x4_f16(gpu_f16 *dst, uint32_t qw, float sc, float bc)
{
	uint2 pk;
	pk.x = wmma_pack2<gpu_f16>(fmaf(static_cast<float>(qw & 0xFFu), sc, bc),
				    fmaf(static_cast<float>((qw >> 8) & 0xFFu), sc, bc));
	pk.y = wmma_pack2<gpu_f16>(fmaf(static_cast<float>((qw >> 16) & 0xFFu), sc, bc),
				    fmaf(static_cast<float>((qw >> 24) & 0xFFu), sc, bc));
	__builtin_memcpy(dst, &pk, sizeof(pk));
}


/*
 * Compile-time code-specialized 64 x 32 B-tile loader for FITQ_KIND_PACKED (n0 % 16 == 0).
 * Because 128 threads step rr by +16 (4 iterations per thread), lr = rr & 15 and cg = tid & 7 are
 * invariant across all 4 iterations: bit-extraction offsets and SWAR multipliers are hoisted once
 * per thread, dequant uses a single FMA per element, and sh_B writes use 64-bit uint2 packs.
 */
template <uint32_t CODE>
__device__ __forceinline__ void fitq_wmma_load_b_tile_packed_f16(
	gpu_f16        *sh_B,
	const uint8_t  *W,
	const uint16_t *s_row,
	uint32_t        n0,
	uint32_t        R,
	uint32_t        k0,
	uint32_t        K,
	uint32_t        w_row_bytes,
	float           unit_f32,
	uint32_t        tid)
{
	const uint32_t rr0 = tid >> 3; /* 0..15 */
	const uint32_t cg  = tid & 7u; /* 0..7  */
	const uint32_t c0  = cg << 2;
	const uint32_t k   = k0 + c0;
	if (k >= K) {
		const uint2 z = make_uint2(0u, 0u);
#pragma unroll
		for (uint32_t it = 0u; it < 4u; it++) {
			const uint32_t rr = rr0 + (it << 4);
			__builtin_memcpy(sh_B + rr * WMMA_LDS + c0, &z, sizeof(z));
		}
		return;
	}

	constexpr uint32_t w_words = (CODE == FITQ_CODE_T2)   ? 16u :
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

	const uint32_t cg4  = cg & 3u;
	const uint32_t step = (rr0 << 2) | cg4;
	const uint32_t jt   = k >> 4;
	const uint8_t *tp_bytes = W + static_cast<uint64_t>(n0 >> 4) * w_row_bytes +
				  static_cast<uint64_t>(jt) * w_words * 4ull;

	if constexpr (CODE <= FITQ_CODE_T3) {
		constexpr uint32_t kS = (CODE == FITQ_CODE_T2) ? 8u : ((CODE == FITQ_CODE_T2P5) ? 10u : 12u);
		constexpr uint32_t B  = w_words << 5;
		const uint32_t e      = (step + 1u) * kS;
		const uint32_t start  = (e >= 32u) ? (e - 32u) : (e + B - 32u);
		const uint32_t wi     = start >> 5;
		const uint32_t bo     = start & 31u;
		const uint32_t wn     = (wi + 1u == w_words) ? 0u : (wi + 1u);
		const uint32_t rsh    = 32u - bo;
		const uint32_t syav_k = kFitqHipSyavK[cg4];
#pragma unroll
		for (uint32_t it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
			const uint32_t rr  = rr0 + (it << 4);
			const uint32_t r   = n0 + rr;
			gpu_f16       *dst = sh_B + rr * WMMA_LDS + c0;
			if (r >= R) {
				const uint2 z = make_uint2(0u, 0u);
				__builtin_memcpy(dst, &z, sizeof(z));
				continue;
			}
			const uint32_t *tp = reinterpret_cast<const uint32_t *>(tp_bytes);
			const uint32_t  a  = tp[wi];
			const uint32_t  x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
			const uint32_t  qw = fitq_swar_syav(x, syav_k);
			const float     sc = unit_f32 * f16_bits_to_f32(s_row[r]);
			fitq_store_u8x4_f16(dst, qw, sc, -centre * sc);
		}
	} else if constexpr (CODE == FITQ_CODE_T3P5) {
		const uint32_t e     = (step + 1u) * 6u;
		const uint32_t start = (e >= 24u) ? (e - 24u) : (e + 360u);
		const uint32_t wi    = start >> 5;
		const uint32_t bo    = start & 31u;
		const uint32_t wn    = (wi + 1u == 12u) ? 0u : (wi + 1u);
		const uint32_t k0_c  = kFitqHipK0[cg4];
		const uint32_t fi    = 12u + (step >> 2);
		const uint32_t fsh   = cg4 << 1;
#pragma unroll
		for (uint32_t it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
			const uint32_t rr  = rr0 + (it << 4);
			const uint32_t r   = n0 + rr;
			gpu_f16       *dst = sh_B + rr * WMMA_LDS + c0;
			if (r >= R) {
				const uint2 z = make_uint2(0u, 0u);
				__builtin_memcpy(dst, &z, sizeof(z));
				continue;
			}
			const uint32_t *tp = reinterpret_cast<const uint32_t *>(tp_bytes);
			const uint32_t  a  = tp[wi];
			const uint32_t  x  = (bo <= 8u)
						     ? ((a >> (8u - bo)) & 0xFFFFFFu)
						     : (((a << (bo - 8u)) | (tp[wn] >> (40u - bo))) & 0xFFFFFFu);
			const uint32_t  cv = fitq_swar_q2_coarse(x, k0_c);
			const uint32_t  fv = (tp[fi] >> fsh) & 0x03030303u;
			const uint32_t  qw = cv + (fv << 2);
			const float     sc = unit_f32 * f16_bits_to_f32(s_row[r]);
			fitq_store_u8x4_f16(dst, qw, sc, -centre * sc);
		}
	} else {
		const uint32_t e     = (step + 1u) << 3;
		const uint32_t start = (e >= 32u) ? (e - 32u) : (e + 480u);
		const uint32_t wi    = start >> 5;
		const uint32_t bo    = start & 31u;
		const uint32_t wn    = (wi + 1u) & 15u;
		const uint32_t rsh   = 32u - bo;
		const uint32_t k0_c  = kFitqHipK0[cg4];
		const uint32_t k1_c  = kFitqHipK1[cg4];

		if constexpr (CODE == FITQ_CODE_T4) {
			const uint32_t fi  = 16u + (step >> 2);
			const uint32_t fsh = cg4 << 1;
#pragma unroll
			for (uint32_t it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
				const uint32_t rr  = rr0 + (it << 4);
				const uint32_t r   = n0 + rr;
				gpu_f16       *dst = sh_B + rr * WMMA_LDS + c0;
				if (r >= R) {
					const uint2 z = make_uint2(0u, 0u);
					__builtin_memcpy(dst, &z, sizeof(z));
					continue;
				}
				const uint32_t *tp = reinterpret_cast<const uint32_t *>(tp_bytes);
				const uint32_t  a  = tp[wi];
				const uint32_t  x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
				const uint32_t  cv = fitq_swar_q3_coarse(x, k0_c, k1_c);
				const uint32_t  fv = (tp[fi] >> fsh) & 0x03030303u;
				const uint32_t  qw = cv + (fv << 2);
				const float     sc = unit_f32 * f16_bits_to_f32(s_row[r]);
				fitq_store_u8x4_f16(dst, qw, sc, -centre * sc);
			}
		} else if constexpr (CODE == FITQ_CODE_T5) {
			const FitqHipT5FinePlan fp = fitq_t5_fine_plan(step);
#pragma unroll
			for (uint32_t it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
				const uint32_t rr  = rr0 + (it << 4);
				const uint32_t r   = n0 + rr;
				gpu_f16       *dst = sh_B + rr * WMMA_LDS + c0;
				if (r >= R) {
					const uint2 z = make_uint2(0u, 0u);
					__builtin_memcpy(dst, &z, sizeof(z));
					continue;
				}
				const uint32_t *tp = reinterpret_cast<const uint32_t *>(tp_bytes);
				const uint32_t  a  = tp[wi];
				const uint32_t  x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
				const uint32_t  cv = fitq_swar_q3_coarse(x, k0_c, k1_c);
				uint32_t        fv = (tp[fp.fi0] >> fp.sh0) & fp.m0;
				if (fp.two_words)
					fv |= (tp[fp.fi1] >> fp.sh1) & fp.m1;
				const uint32_t  qw = (cv << 2) + 7u * fv;
				const float     sc = unit_f32 * f16_bits_to_f32(s_row[r]);
				fitq_store_u8x4_f16(dst, qw, sc, -centre * sc);
			}
		} else {
			const uint32_t fi  = 16u + (step >> 1);
			const uint32_t fsh = (step & 1u) << 2;
#pragma unroll
			for (uint32_t it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
				const uint32_t rr  = rr0 + (it << 4);
				const uint32_t r   = n0 + rr;
				gpu_f16       *dst = sh_B + rr * WMMA_LDS + c0;
				if (r >= R) {
					const uint2 z = make_uint2(0u, 0u);
					__builtin_memcpy(dst, &z, sizeof(z));
					continue;
				}
				const uint32_t *tp = reinterpret_cast<const uint32_t *>(tp_bytes);
				const uint32_t  a  = tp[wi];
				const uint32_t  x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
				const uint32_t  cv = fitq_swar_q3_coarse(x, k0_c, k1_c);
				const uint32_t  fv = (tp[fi] >> fsh) & 0x0F0F0F0Fu;
				const uint32_t  qw = (cv << 2) + 3u * fv;
				const float     sc = unit_f32 * f16_bits_to_f32(s_row[r]);
				fitq_store_u8x4_f16(dst, qw, sc, -centre * sc);
			}
		}
	}
}

__device__ __forceinline__ void fitq_wmma_load_b_tile_f16(
	gpu_f16        *sh_B,
	const uint8_t  *W,
	const uint16_t *s_row,
	uint32_t        n0,
	uint32_t        R,
	uint32_t        k0,
	uint32_t        K,
	uint32_t        w_row_bytes,
	uint32_t        kind,
	uint32_t        code,
	float           unit_f32,
	uint32_t        w_words,
	uint32_t        tid)
{
	if (kind == FITQ_KIND_PACKED && (n0 & 15u) == 0u) {
		switch (code) {
		case FITQ_CODE_T2:   fitq_wmma_load_b_tile_packed_f16<FITQ_CODE_T2>(sh_B, W, s_row, n0, R, k0, K, w_row_bytes, unit_f32, tid);   return;
		case FITQ_CODE_T2P5: fitq_wmma_load_b_tile_packed_f16<FITQ_CODE_T2P5>(sh_B, W, s_row, n0, R, k0, K, w_row_bytes, unit_f32, tid); return;
		case FITQ_CODE_T3:   fitq_wmma_load_b_tile_packed_f16<FITQ_CODE_T3>(sh_B, W, s_row, n0, R, k0, K, w_row_bytes, unit_f32, tid);   return;
		case FITQ_CODE_T3P5: fitq_wmma_load_b_tile_packed_f16<FITQ_CODE_T3P5>(sh_B, W, s_row, n0, R, k0, K, w_row_bytes, unit_f32, tid); return;
		case FITQ_CODE_T4:   fitq_wmma_load_b_tile_packed_f16<FITQ_CODE_T4>(sh_B, W, s_row, n0, R, k0, K, w_row_bytes, unit_f32, tid);   return;
		case FITQ_CODE_T5:   fitq_wmma_load_b_tile_packed_f16<FITQ_CODE_T5>(sh_B, W, s_row, n0, R, k0, K, w_row_bytes, unit_f32, tid);   return;
		default:             fitq_wmma_load_b_tile_packed_f16<FITQ_CODE_T6>(sh_B, W, s_row, n0, R, k0, K, w_row_bytes, unit_f32, tid);   return;
		}
	}

	/* 128 threads cooperatively decode 64 rows x 8 groups of 4 cols = 512 4-element groups. */
	const float centre = (kind == FITQ_KIND_PACKED || kind == FITQ_KIND_PACKEDROW)
				     ? fitq_centre_f32(code)
				     : 128.0f;
	for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
		const uint32_t rr = idx >> 3;
		const uint32_t cg = idx & 7u;
		const uint32_t r  = n0 + rr;
		const uint32_t c0 = cg * 4u;
		const uint32_t k  = k0 + c0;
		gpu_f16       *dst = sh_B + rr * WMMA_LDS + c0;
		if (r >= R || k >= K) {
			const uint2 z = make_uint2(0u, 0u);
			__builtin_memcpy(dst, &z, sizeof(z));
			continue;
		}
		const float sr = f16_bits_to_f32(s_row[r]);
		float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
		if (kind == FITQ_KIND_PLAIN8 || kind == FITQ_KIND_INT8ROW) {
			const uint8_t *rp = W + static_cast<uint64_t>(r) * w_row_bytes + k;
			v0 = (k + 0u < K) ? (sr * static_cast<float>(static_cast<int32_t>(rp[0]) - 128)) : 0.0f;
			v1 = (k + 1u < K) ? (sr * static_cast<float>(static_cast<int32_t>(rp[1]) - 128)) : 0.0f;
			v2 = (k + 2u < K) ? (sr * static_cast<float>(static_cast<int32_t>(rp[2]) - 128)) : 0.0f;
			v3 = (k + 3u < K) ? (sr * static_cast<float>(static_cast<int32_t>(rp[3]) - 128)) : 0.0f;
		} else if (kind == FITQ_KIND_PACKEDROW) {
			const uint32_t  piece_idx   = k >> 8;
			const uint32_t  in_piece    = k & 255u;
			const uint32_t  piece_start = piece_idx << 8;
			const uint32_t  piece_vals  = min(256u, K - piece_start);
			const uint32_t *wp = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(r) * w_row_bytes) +
					     static_cast<uint64_t>(piece_idx) * w_words;
			const uint32_t step = in_piece >> 2;
			const uint32_t qw   = (piece_vals == 256u)
						      ? fitq_decode_tile_step(wp, code, step)
						      : fitq_decode_ring_step(wp, code, piece_vals, step);
			const float sc = unit_f32 * sr;
			const float bc = -centre * sc;
			v0 = fmaf(static_cast<float>(qw & 0xFFu), sc, bc);
			v1 = fmaf(static_cast<float>((qw >> 8) & 0xFFu), sc, bc);
			v2 = fmaf(static_cast<float>((qw >> 16) & 0xFFu), sc, bc);
			v3 = fmaf(static_cast<float>((qw >> 24) & 0xFFu), sc, bc);
		} else {
			const uint32_t  tr   = r >> 4;
			const uint32_t  lr   = r & 15u;
			const uint32_t  jt   = k >> 4;
			const uint32_t  step = (lr << 2) | (cg & 3u);
			const uint32_t *tp   = reinterpret_cast<const uint32_t *>(
				W + static_cast<uint64_t>(tr) * w_row_bytes + static_cast<uint64_t>(jt) * w_words * 4ull);
			const uint32_t qw = fitq_decode_tile_step(tp, code, step);
			const float sc = unit_f32 * sr;
			const float bc = -centre * sc;
			v0 = fmaf(static_cast<float>(qw & 0xFFu), sc, bc);
			v1 = fmaf(static_cast<float>((qw >> 8) & 0xFFu), sc, bc);
			v2 = fmaf(static_cast<float>((qw >> 16) & 0xFFu), sc, bc);
			v3 = fmaf(static_cast<float>((qw >> 24) & 0xFFu), sc, bc);
		}
		uint2 pk;
		pk.x = wmma_pack2<gpu_f16>(v0, v1);
		pk.y = wmma_pack2<gpu_f16>(v2, v3);
		__builtin_memcpy(dst, &pk, sizeof(pk));
	}
}

#if CINDER_HAS_NATIVE_I8_WMMA
/*
 * INT8 B-tile loader for RDNA 4 v_wmma_i32_16x16x16_iu8 (383 TOPS), used by the `_a8` kernels
 * (--fast-prefill): weights decode exactly, activations are per-32 INT8 (lossy).
 * Decodes FITQ u8 codes (packed t2..t6, packedrow, plain8, int8row) directly to signed
 * int8 = u8 - 128 via a single 32-bit XOR (^ 0x80808080u) with zero FP conversion inside
 * the K-loop. The per-code centre offset (128 - centre) and per-row scale (unit * s_row)
 * are applied once in the epilogue using sh_a_sum[row]; formats without a centre skip that term.
 */
__device__ __forceinline__ void fitq_wmma_load_b_tile_i8(
	int8_t        *sh_B,
	const uint8_t *W,
	uint32_t       n0,
	uint32_t       R,
	uint32_t       k0,
	uint32_t       K,
	uint32_t       w_row_bytes,
	uint32_t       kind,
	uint32_t       code,
	uint32_t       w_words,
	uint32_t       tid)
{
	for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
		const uint32_t rr = idx >> 3;
		const uint32_t cg = idx & 7u;
		const uint32_t r  = n0 + rr;
		const uint32_t c0 = cg * 4u;
		const uint32_t k  = k0 + c0;
		int8_t        *dst = sh_B + rr * WMMA_I8_LDS + c0;
		if (r >= R || k >= K) {
			const uint32_t z = 0u;
			__builtin_memcpy(dst, &z, sizeof(z));
			continue;
		}
		uint32_t qw = 0u;
		if (kind == FITQ_KIND_PLAIN8 || kind == FITQ_KIND_INT8ROW) {
			const uint8_t *rp = W + static_cast<uint64_t>(r) * w_row_bytes + k;
			if (k + 4u <= K) {
				__builtin_memcpy(&qw, rp, sizeof(qw));
				qw ^= 0x80808080u;
			} else {
				const uint32_t b0 = (rp[0] ^ 0x80u);
				const uint32_t b1 = (k + 1u < K) ? (rp[1] ^ 0x80u) : 0u;
				const uint32_t b2 = (k + 2u < K) ? (rp[2] ^ 0x80u) : 0u;
				const uint32_t b3 = (k + 3u < K) ? (rp[3] ^ 0x80u) : 0u;
				qw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
			}
		} else if (kind == FITQ_KIND_PACKEDROW) {
			const uint32_t  piece_idx   = k >> 8;
			const uint32_t  in_piece    = k & 255u;
			const uint32_t  piece_start = piece_idx << 8;
			const uint32_t  piece_vals  = min(256u, K - piece_start);
			const uint32_t *wp = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(r) * w_row_bytes) +
					     static_cast<uint64_t>(piece_idx) * w_words;
			const uint32_t step = in_piece >> 2;
			qw = ((piece_vals == 256u)
				      ? fitq_decode_tile_step(wp, code, step)
				      : fitq_decode_ring_step(wp, code, piece_vals, step)) ^ 0x80808080u;
			if (k + 4u > K) {
				const uint32_t valid = K - k;
				qw &= (valid == 1u) ? 0x000000FFu : ((valid == 2u) ? 0x0000FFFFu : 0x00FFFFFFu);
			}
		} else {
			const uint32_t  tr   = r >> 4;
			const uint32_t  lr   = r & 15u;
			const uint32_t  jt   = k >> 4;
			const uint32_t  step = (lr << 2) | (cg & 3u);
			const uint32_t *tp   = reinterpret_cast<const uint32_t *>(
				W + static_cast<uint64_t>(tr) * w_row_bytes + static_cast<uint64_t>(jt) * w_words * 4ull);
			qw = fitq_decode_tile_step(tp, code, step) ^ 0x80808080u;
			if (k + 4u > K) {
				const uint32_t valid = K - k;
				qw &= (valid == 1u) ? 0x000000FFu : ((valid == 2u) ? 0x0000FFFFu : 0x00FFFFFFu);
			}
		}
		__builtin_memcpy(dst, &qw, sizeof(qw));
	}
}

/*
 * Y[row, col] = fma(c + a_sum[row] * delta_centre, unit * s_row[col], bias). The driver passes
 * sh_a_sum == nullptr when it did not track row sums (formats without a centre, delta_centre == 0), in
 * which case the correction term is skipped rather than reading uninitialised LDS (0 * NaN is NaN).
 */
__device__ __forceinline__ void fitq_wmma_epilogue_store_i8(
	float          *Y,
	uint32_t        ldy,
	const uint16_t *s_row,
	const float    *bias,
	uint32_t        has_bias,
	float           unit_f32,
	float           delta_centre,
	const f32x8    (&c)[2][2],
	const float    *sh_a_sum,
	uint32_t        rows_valid,
	uint32_t        n0,
	uint32_t        n_valid,
	uint32_t        wave,
	uint32_t        lane)
{
	const uint32_t wm = wave >> 1;
	const uint32_t wn = wave & 1u;
	const bool apply_centre = (sh_a_sum != nullptr) && (delta_centre != 0.0f);
#pragma unroll
	for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
		for (uint32_t fj = 0u; fj < 2u; fj++) {
			const uint32_t col = n0 + wn * 32u + fj * 16u + wmma_c_col(lane);
			if (col >= n_valid)
				continue;
			const float sc = unit_f32 * f16_bits_to_f32(s_row[col]);
			const float bv = (has_bias != 0u) ? bias[col] : 0.0f;
#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const uint32_t row = wm * 32u + fi * 16u + wmma_c_row(lane, e);
				if (row < rows_valid) {
					const float raw = apply_centre ? fmaf(sh_a_sum[row], delta_centre, c[fi][fj][e])
								       : c[fi][fj][e];
					Y[static_cast<uint64_t>(row) * ldy + col] = fmaf(raw, sc, bv);
				}
			}
		}
	}
}
#endif /* CINDER_HAS_NATIVE_I8_WMMA */


#endif /* CINDER_FITQ_DECODE_WMMA_HIP */
