/*
 * Cinder: kernels/metal/quant/quant_fitq_dot.metal
 *
 * The FITQ decode is derived from the FITQ FORMAT.md section 6.6 reference decoder, Copyright 2026 Morrowmake,
 * Apache-2.0; modified (re-expressed as Metal kernels). See THIRD_PARTY_LICENSES.md section 4.
 *
 * Coalesced simdgroup & threadgroup dot-product primitives for Metal 3.1
 * FITQ GEMV and MoE GEMV kernels.
 */
#ifndef CINDER_ENGINE_QUANT_FITQ_DOT_METAL
#define CINDER_ENGINE_QUANT_FITQ_DOT_METAL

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

inline float fitq_fma_plain8x4(float4 xv, uchar4 u, float acc)
{
	acc = fma(xv.x, float(int(u.x) - 128), acc);
	acc = fma(xv.y, float(int(u.y) - 128), acc);
	acc = fma(xv.z, float(int(u.z) - 128), acc);
	acc = fma(xv.w, float(int(u.w) - 128), acc);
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
			acc0 = fitq_fma_u8x4(xv0, fitq_swar_syav(x0_0, syav_k), centre, acc0);
			const uint x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
			acc1 = fitq_fma_u8x4(xv0, fitq_swar_syav(x1_0, syav_k), centre, acc1);
			const uint x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
			acc0 = fitq_fma_u8x4(xv1, fitq_swar_syav(x0_1, syav_k), centre, acc0);
			const uint x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
			acc1 = fitq_fma_u8x4(xv1, fitq_swar_syav(x1_1, syav_k), centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint   a0 = tp[wi0];
			const uint   a1 = tp[wi1];
			const uint   x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
			const uint   x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
			const float4 xv = x4[(jt << 2) | cg];
			acc0 = fitq_fma_u8x4(xv, fitq_swar_syav(x0, syav_k), centre, acc0);
			acc1 = fitq_fma_u8x4(xv, fitq_swar_syav(x1, syav_k), centre, acc1);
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
			acc0 = fitq_fma_u8x4(xv0, fitq_swar_q2_coarse(x0_0, k0_c) + (((f0_0 >> fsh) & 0x03030303u) << 2), centre, acc0);
			const uint x1_0 = (bo <= 8u) ? ((a1_0 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a1_0 << (bo - 8u)) | (b1_0 >> (40u - bo))) & 0xFFFFFFu);
			acc1 = fitq_fma_u8x4(xv0, fitq_swar_q2_coarse(x1_0, k0_c) + (((f1_0 >> fsh) & 0x03030303u) << 2), centre, acc1);
			const uint x0_1 = (bo <= 8u) ? ((a0_1 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a0_1 << (bo - 8u)) | (b0_1 >> (40u - bo))) & 0xFFFFFFu);
			acc0 = fitq_fma_u8x4(xv1, fitq_swar_q2_coarse(x0_1, k0_c) + (((f0_1 >> fsh) & 0x03030303u) << 2), centre, acc0);
			const uint x1_1 = (bo <= 8u) ? ((a1_1 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a1_1 << (bo - 8u)) | (b1_1 >> (40u - bo))) & 0xFFFFFFu);
			acc1 = fitq_fma_u8x4(xv1, fitq_swar_q2_coarse(x1_1, k0_c) + (((f1_1 >> fsh) & 0x03030303u) << 2), centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint   a0 = tp[wi0];
			const uint   a1 = tp[wi1];
			const uint   x0 = (bo <= 8u) ? ((a0 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a0 << (bo - 8u)) | (tp[wn0] >> (40u - bo))) & 0xFFFFFFu);
			const uint   x1 = (bo <= 8u) ? ((a1 >> (8u - bo)) & 0xFFFFFFu)
						     : (((a1 << (bo - 8u)) | (tp[wn1] >> (40u - bo))) & 0xFFFFFFu);
			const float4 xv = x4[(jt << 2) | cg];
			acc0 = fitq_fma_u8x4(xv, fitq_swar_q2_coarse(x0, k0_c) + (((tp[fi0] >> fsh) & 0x03030303u) << 2), centre, acc0);
			acc1 = fitq_fma_u8x4(xv, fitq_swar_q2_coarse(x1, k0_c) + (((tp[fi1] >> fsh) & 0x03030303u) << 2), centre, acc1);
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
			acc0 = fitq_fma_u8x4(xv0, fitq_swar_q3_coarse(x0_0, k0_c, k1_c) + (((f0_0 >> fsh) & 0x03030303u) << 2), centre, acc0);
			const uint x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
			acc1 = fitq_fma_u8x4(xv0, fitq_swar_q3_coarse(x1_0, k0_c, k1_c) + (((f1_0 >> fsh) & 0x03030303u) << 2), centre, acc1);
			const uint x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
			acc0 = fitq_fma_u8x4(xv1, fitq_swar_q3_coarse(x0_1, k0_c, k1_c) + (((f0_1 >> fsh) & 0x03030303u) << 2), centre, acc0);
			const uint x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
			acc1 = fitq_fma_u8x4(xv1, fitq_swar_q3_coarse(x1_1, k0_c, k1_c) + (((f1_1 >> fsh) & 0x03030303u) << 2), centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint   a0 = tp[wi0];
			const uint   a1 = tp[wi1];
			const uint   x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
			const uint   x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
			const float4 xv = x4[(jt << 2) | cg];
			acc0 = fitq_fma_u8x4(xv, fitq_swar_q3_coarse(x0, k0_c, k1_c) + (((tp[fi0] >> fsh) & 0x03030303u) << 2), centre, acc0);
			acc1 = fitq_fma_u8x4(xv, fitq_swar_q3_coarse(x1, k0_c, k1_c) + (((tp[fi1] >> fsh) & 0x03030303u) << 2), centre, acc1);
		}
		return float2(acc0, acc1);
	}

	if (CODE == FITQ_CODE_T5) {
		const FitqT5FinePlan fp = fitq_t5_fine_plan(step0);
		const uint fi0_r1       = fp.fi0 + 12u;
		const uint fi1_r1       = fp.fi1 + 12u;
		for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
			device const uint *tp1 = tp + step1_w;
			const uint   a0_0 = tp[wi0];
			const uint   a1_0 = tp[wi1];
			const uint   b0_0 = (bo == 0u) ? 0u : tp[wn0];
			const uint   b1_0 = (bo == 0u) ? 0u : tp[wn1];
			const uint   f0a  = tp[fp.fi0];
			const uint   f0b  = fp.two_words ? tp[fp.fi1] : 0u;
			const uint   f1a  = tp[fi0_r1];
			const uint   f1b  = fp.two_words ? tp[fi1_r1] : 0u;
			const float4 xv0  = x4[(jt << 2) | cg];
			const uint   a0_1 = tp1[wi0];
			const uint   a1_1 = tp1[wi1];
			const uint   b0_1 = (bo == 0u) ? 0u : tp1[wn0];
			const uint   b1_1 = (bo == 0u) ? 0u : tp1[wn1];
			const uint   g0a  = tp1[fp.fi0];
			const uint   g0b  = fp.two_words ? tp1[fp.fi1] : 0u;
			const uint   g1a  = tp1[fi0_r1];
			const uint   g1b  = fp.two_words ? tp1[fi1_r1] : 0u;
			const float4 xv1  = x4[((jt + n_sg) << 2) | cg];

			const uint x0_0 = (bo == 0u) ? a0_0 : ((a0_0 << bo) | (b0_0 >> rsh));
			const uint fv0_0 = ((f0a >> fp.sh0) & fp.m0) | (fp.two_words ? ((f0b >> fp.sh1) & fp.m1) : 0u);
			acc0 = fitq_fma_u8x4(xv0, (fitq_swar_q3_coarse(x0_0, k0_c, k1_c) << 2) + 7u * fv0_0, centre, acc0);

			const uint x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
			const uint fv1_0 = ((f1a >> fp.sh0) & fp.m0) | (fp.two_words ? ((f1b >> fp.sh1) & fp.m1) : 0u);
			acc1 = fitq_fma_u8x4(xv0, (fitq_swar_q3_coarse(x1_0, k0_c, k1_c) << 2) + 7u * fv1_0, centre, acc1);

			const uint x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
			const uint fv0_1 = ((g0a >> fp.sh0) & fp.m0) | (fp.two_words ? ((g0b >> fp.sh1) & fp.m1) : 0u);
			acc0 = fitq_fma_u8x4(xv1, (fitq_swar_q3_coarse(x0_1, k0_c, k1_c) << 2) + 7u * fv0_1, centre, acc0);

			const uint x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
			const uint fv1_1 = ((g1a >> fp.sh0) & fp.m0) | (fp.two_words ? ((g1b >> fp.sh1) & fp.m1) : 0u);
			acc1 = fitq_fma_u8x4(xv1, (fitq_swar_q3_coarse(x1_1, k0_c, k1_c) << 2) + 7u * fv1_1, centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint   a0  = tp[wi0];
			const uint   a1  = tp[wi1];
			const uint   x0  = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
			const uint   x1  = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
			const float4 xv  = x4[(jt << 2) | cg];
			uint         fv0 = (tp[fp.fi0] >> fp.sh0) & fp.m0;
			if (fp.two_words) fv0 |= (tp[fp.fi1] >> fp.sh1) & fp.m1;
			acc0 = fitq_fma_u8x4(xv, (fitq_swar_q3_coarse(x0, k0_c, k1_c) << 2) + 7u * fv0, centre, acc0);
			uint         fv1 = (tp[fi0_r1] >> fp.sh0) & fp.m0;
			if (fp.two_words) fv1 |= (tp[fi1_r1] >> fp.sh1) & fp.m1;
			acc1 = fitq_fma_u8x4(xv, (fitq_swar_q3_coarse(x1, k0_c, k1_c) << 2) + 7u * fv1, centre, acc1);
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
		acc0 = fitq_fma_u8x4(xv0, (fitq_swar_q3_coarse(x0_0, k0_c, k1_c) << 2) + 3u * ((f0_0 >> fsh) & 0x0F0F0F0Fu), centre, acc0);
		const uint x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
		acc1 = fitq_fma_u8x4(xv0, (fitq_swar_q3_coarse(x1_0, k0_c, k1_c) << 2) + 3u * ((f1_0 >> fsh) & 0x0F0F0F0Fu), centre, acc1);
		const uint x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
		acc0 = fitq_fma_u8x4(xv1, (fitq_swar_q3_coarse(x0_1, k0_c, k1_c) << 2) + 3u * ((f0_1 >> fsh) & 0x0F0F0F0Fu), centre, acc0);
		const uint x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
		acc1 = fitq_fma_u8x4(xv1, (fitq_swar_q3_coarse(x1_1, k0_c, k1_c) << 2) + 3u * ((f1_1 >> fsh) & 0x0F0F0F0Fu), centre, acc1);
	}
	if (jt < n_ktiles) {
		const uint   a0 = tp[wi0];
		const uint   a1 = tp[wi1];
		const uint   x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
		const uint   x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
		const float4 xv = x4[(jt << 2) | cg];
		acc0 = fitq_fma_u8x4(xv, (fitq_swar_q3_coarse(x0, k0_c, k1_c) << 2) + 3u * ((tp[fi0] >> fsh) & 0x0F0F0F0Fu), centre, acc0);
		acc1 = fitq_fma_u8x4(xv, (fitq_swar_q3_coarse(x1, k0_c, k1_c) << 2) + 3u * ((tp[fi1] >> fsh) & 0x0F0F0F0Fu), centre, acc1);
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
			       uint                sg,
			       uint                n_sg,
			       uint                lane,
			       threadgroup float  *sh_acc)
{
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
			acc.x = fitq_fma_plain8x4(xv0, u0_0, acc.x);
			acc.y = fitq_fma_plain8x4(xv0, u1_0, acc.y);
			acc.x = fitq_fma_plain8x4(xv1, u0_1, acc.x);
			acc.y = fitq_fma_plain8x4(xv1, u1_1, acc.y);
		}
		if (g < n_vec4) {
			const uchar4 u0 = rp4_0[g];
			const uchar4 u1 = rp4_1[g];
			const float4 xv = x4[g];
			acc.x = fitq_fma_plain8x4(xv, u0, acc.x);
			acc.y = fitq_fma_plain8x4(xv, u1, acc.y);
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

#endif /* CINDER_ENGINE_QUANT_FITQ_DOT_METAL */
