/*
 * Cinder: kernels/hip/quant/quant_fitq_dot.hip
 *
 * The FITQ decode is derived from the FITQ FORMAT.md section 6.6 reference decoder, Copyright 2026 Morrowmake,
 * Apache-2.0; modified (re-expressed as HIP kernels). See THIRD_PARTY_LICENSES.md section 4.
 *
 * Coalesced Wave32 & workgroup dot-product primitives for HIP 7 FITQ
 * GEMV and MoE GEMV kernels.
 */
#ifndef CINDER_QUANT_FITQ_DOT_HIP
#define CINDER_QUANT_FITQ_DOT_HIP

#include "hip/core/hip_common.hip"

/* 4. High-occupancy coalesced Wave32 Decode / Scalar GEMV                    */
/*    - FITQ_KIND_PACKED / FITQ_KIND_PLAIN8 (dense & MoE): 32 or 128 threads  */
/*      (1 or 4 wave32s) per 16 output rows (full 16x16 tile strip, 2 rows/   */
/*      lane, 2x K-tile load-pipelined unroll; zero LDS/barriers for 1-wave,  */
/*      single 256-byte LDS reduction at epilogue for 4-wave K-split)         */
/*      Grid: (R / 16, n_tokens, 1), Block: (32 or 128, 1, 1)                 */
/*    - Int8Row / PackedRow (dense): 128 threads (4 wave32) / 4 rows          */
/*      Grid: (ceil(R / 4), n_tokens, 1), Block: (128, 1, 1)                  */
/*    When rot_out > 1, output rotation + bias are applied by fitq_rotate_out */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ float fitq_fma_u8x4(float4 xv, uint32_t qw, float centre, float acc)
{
	acc = fmaf(xv.x, static_cast<float>(qw & 0xFFu)         - centre, acc);
	acc = fmaf(xv.y, static_cast<float>((qw >> 8) & 0xFFu)  - centre, acc);
	acc = fmaf(xv.z, static_cast<float>((qw >> 16) & 0xFFu) - centre, acc);
	acc = fmaf(xv.w, static_cast<float>((qw >> 24) & 0xFFu) - centre, acc);
	return acc;
}

__device__ __forceinline__ float fitq_fma_plain8x4(float4 xv, uchar4 u, float acc)
{
	acc = fmaf(xv.x, static_cast<float>(static_cast<int32_t>(u.x) - 128), acc);
	acc = fmaf(xv.y, static_cast<float>(static_cast<int32_t>(u.y) - 128), acc);
	acc = fmaf(xv.z, static_cast<float>(static_cast<int32_t>(u.z) - 128), acc);
	acc = fmaf(xv.w, static_cast<float>(static_cast<int32_t>(u.w) - 128), acc);
	return acc;
}

template <uint32_t CODE>
__device__ __forceinline__ float2 fitq_dot_packed_lane2(const uint32_t *tp,
							const float4   *x4,
							uint32_t        n_ktiles,
							uint32_t        step0,
							uint32_t        cg,
							uint32_t        sg,
							uint32_t        n_sg)
{
	float acc0 = 0.0f;
	float acc1 = 0.0f;

	if constexpr (CODE <= FITQ_CODE_T3) {
		constexpr uint32_t kS      = (CODE == FITQ_CODE_T2) ? 8u : ((CODE == FITQ_CODE_T2P5) ? 10u : 12u);
		constexpr uint32_t nw      = (CODE == FITQ_CODE_T2) ? 16u : ((CODE == FITQ_CODE_T2P5) ? 20u : 24u);
		constexpr uint32_t half_nw = nw >> 1;
		constexpr uint32_t B       = nw << 5;
		constexpr float    centre  = 32347.0f * (1.0f / 256.0f);
		const uint32_t     e0      = (step0 + 1u) * kS;
		const uint32_t     start0  = (e0 >= 32u) ? (e0 - 32u) : (e0 + B - 32u);
		const uint32_t     wi0     = start0 >> 5;
		const uint32_t     bo      = start0 & 31u;
		const uint32_t     wn0     = (wi0 + 1u == nw) ? 0u : (wi0 + 1u);
		const uint32_t     wi1     = (wi0 >= half_nw) ? (wi0 - half_nw) : (wi0 + half_nw);
		const uint32_t     wn1     = (wn0 >= half_nw) ? (wn0 - half_nw) : (wn0 + half_nw);
		const uint32_t     rsh     = 32u - bo;
		const uint32_t     syav_k  = kFitqHipSyavK[cg];
		const uint32_t     step1_w = nw * n_sg;
		const uint32_t     step2_w = step1_w << 1;
		const uint32_t     jt_step = n_sg << 1;
		tp += static_cast<uint64_t>(sg) * nw;
		uint32_t jt = sg;
		for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
			const uint32_t *tp1  = tp + step1_w;
			const uint32_t  a0_0 = tp[wi0];
			const uint32_t  a1_0 = tp[wi1];
			const uint32_t  b0_0 = (bo == 0u) ? 0u : tp[wn0];
			const uint32_t  b1_0 = (bo == 0u) ? 0u : tp[wn1];
			const float4    xv0  = x4[(jt << 2) | cg];
			const uint32_t  a0_1 = tp1[wi0];
			const uint32_t  a1_1 = tp1[wi1];
			const uint32_t  b0_1 = (bo == 0u) ? 0u : tp1[wn0];
			const uint32_t  b1_1 = (bo == 0u) ? 0u : tp1[wn1];
			const float4    xv1  = x4[((jt + n_sg) << 2) | cg];

			const uint32_t x0_0 = (bo == 0u) ? a0_0 : ((a0_0 << bo) | (b0_0 >> rsh));
			acc0 = fitq_fma_u8x4(xv0, fitq_swar_syav(x0_0, syav_k), centre, acc0);
			const uint32_t x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
			acc1 = fitq_fma_u8x4(xv0, fitq_swar_syav(x1_0, syav_k), centre, acc1);
			const uint32_t x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
			acc0 = fitq_fma_u8x4(xv1, fitq_swar_syav(x0_1, syav_k), centre, acc0);
			const uint32_t x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
			acc1 = fitq_fma_u8x4(xv1, fitq_swar_syav(x1_1, syav_k), centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint32_t a0 = tp[wi0];
			const uint32_t a1 = tp[wi1];
			const uint32_t x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
			const uint32_t x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
			const float4   xv = x4[(jt << 2) | cg];
			acc0 = fitq_fma_u8x4(xv, fitq_swar_syav(x0, syav_k), centre, acc0);
			acc1 = fitq_fma_u8x4(xv, fitq_swar_syav(x1, syav_k), centre, acc1);
		}
		return make_float2(acc0, acc1);
	} else if constexpr (CODE == FITQ_CODE_T3P5) {
		constexpr float centre  = 5376.0f * (1.0f / 256.0f);
		const uint32_t  e0      = (step0 + 1u) * 6u;
		const uint32_t  start0  = (e0 >= 24u) ? (e0 - 24u) : (e0 + 360u);
		const uint32_t  wi0     = start0 >> 5;
		const uint32_t  bo      = start0 & 31u;
		const uint32_t  wn0     = (wi0 + 1u == 12u) ? 0u : (wi0 + 1u);
		const uint32_t  wi1     = (wi0 >= 6u) ? (wi0 - 6u) : (wi0 + 6u);
		const uint32_t  wn1     = (wn0 >= 6u) ? (wn0 - 6u) : (wn0 + 6u);
		const uint32_t  k0_c    = kFitqHipK0[cg];
		const uint32_t  fi0     = 12u + (step0 >> 2);
		const uint32_t  fi1     = fi0 + 8u;
		const uint32_t  fsh     = cg << 1;
		const uint32_t  step1_w = 28u * n_sg;
		const uint32_t  step2_w = step1_w << 1;
		const uint32_t  jt_step = n_sg << 1;
		tp += static_cast<uint64_t>(sg) * 28ull;
		uint32_t jt = sg;
		for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
			const uint32_t *tp1  = tp + step1_w;
			const uint32_t  a0_0 = tp[wi0];
			const uint32_t  a1_0 = tp[wi1];
			const uint32_t  b0_0 = (bo <= 8u) ? 0u : tp[wn0];
			const uint32_t  b1_0 = (bo <= 8u) ? 0u : tp[wn1];
			const uint32_t  f0_0 = tp[fi0];
			const uint32_t  f1_0 = tp[fi1];
			const float4    xv0  = x4[(jt << 2) | cg];
			const uint32_t  a0_1 = tp1[wi0];
			const uint32_t  a1_1 = tp1[wi1];
			const uint32_t  b0_1 = (bo <= 8u) ? 0u : tp1[wn0];
			const uint32_t  b1_1 = (bo <= 8u) ? 0u : tp1[wn1];
			const uint32_t  f0_1 = tp1[fi0];
			const uint32_t  f1_1 = tp1[fi1];
			const float4    xv1  = x4[((jt + n_sg) << 2) | cg];

			const uint32_t x0_0 = (bo <= 8u) ? ((a0_0 >> (8u - bo)) & 0xFFFFFFu)
							 : (((a0_0 << (bo - 8u)) | (b0_0 >> (40u - bo))) & 0xFFFFFFu);
			acc0 = fitq_fma_u8x4(xv0, fitq_swar_q2_coarse(x0_0, k0_c) + (((f0_0 >> fsh) & 0x03030303u) << 2), centre, acc0);
			const uint32_t x1_0 = (bo <= 8u) ? ((a1_0 >> (8u - bo)) & 0xFFFFFFu)
							 : (((a1_0 << (bo - 8u)) | (b1_0 >> (40u - bo))) & 0xFFFFFFu);
			acc1 = fitq_fma_u8x4(xv0, fitq_swar_q2_coarse(x1_0, k0_c) + (((f1_0 >> fsh) & 0x03030303u) << 2), centre, acc1);
			const uint32_t x0_1 = (bo <= 8u) ? ((a0_1 >> (8u - bo)) & 0xFFFFFFu)
							 : (((a0_1 << (bo - 8u)) | (b0_1 >> (40u - bo))) & 0xFFFFFFu);
			acc0 = fitq_fma_u8x4(xv1, fitq_swar_q2_coarse(x0_1, k0_c) + (((f0_1 >> fsh) & 0x03030303u) << 2), centre, acc0);
			const uint32_t x1_1 = (bo <= 8u) ? ((a1_1 >> (8u - bo)) & 0xFFFFFFu)
							 : (((a1_1 << (bo - 8u)) | (b1_1 >> (40u - bo))) & 0xFFFFFFu);
			acc1 = fitq_fma_u8x4(xv1, fitq_swar_q2_coarse(x1_1, k0_c) + (((f1_1 >> fsh) & 0x03030303u) << 2), centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint32_t a0 = tp[wi0];
			const uint32_t a1 = tp[wi1];
			const uint32_t x0 = (bo <= 8u) ? ((a0 >> (8u - bo)) & 0xFFFFFFu)
						       : (((a0 << (bo - 8u)) | (tp[wn0] >> (40u - bo))) & 0xFFFFFFu);
			const uint32_t x1 = (bo <= 8u) ? ((a1 >> (8u - bo)) & 0xFFFFFFu)
						       : (((a1 << (bo - 8u)) | (tp[wn1] >> (40u - bo))) & 0xFFFFFFu);
			const float4   xv = x4[(jt << 2) | cg];
			acc0 = fitq_fma_u8x4(xv, fitq_swar_q2_coarse(x0, k0_c) + (((tp[fi0] >> fsh) & 0x03030303u) << 2), centre, acc0);
			acc1 = fitq_fma_u8x4(xv, fitq_swar_q2_coarse(x1, k0_c) + (((tp[fi1] >> fsh) & 0x03030303u) << 2), centre, acc1);
		}
		return make_float2(acc0, acc1);
	} else {
		/* Split-trellis Q3 codes: T4 (W=32), T5 (W=40), T6 (W=48) */
		constexpr uint32_t w_words = (CODE == FITQ_CODE_T4) ? 32u : ((CODE == FITQ_CODE_T5) ? 40u : 48u);
		constexpr float    centre  = (CODE == FITQ_CODE_T4)
						     ? (7296.0f * (1.0f / 256.0f))
						     : ((CODE == FITQ_CODE_T5) ? (29312.0f * (1.0f / 256.0f))
									       : (28800.0f * (1.0f / 256.0f)));
		const uint32_t e0      = (step0 + 1u) << 3;
		const uint32_t start0  = (e0 >= 32u) ? (e0 - 32u) : (e0 + 480u);
		const uint32_t wi0     = start0 >> 5;
		const uint32_t bo      = start0 & 31u;
		const uint32_t wn0     = (wi0 + 1u) & 15u;
		const uint32_t wi1     = (wi0 + 8u) & 15u;
		const uint32_t wn1     = (wn0 + 8u) & 15u;
		const uint32_t rsh     = 32u - bo;
		const uint32_t k0_c    = kFitqHipK0[cg];
		const uint32_t k1_c    = kFitqHipK1[cg];
		const uint32_t step1_w = w_words * n_sg;
		const uint32_t step2_w = step1_w << 1;
		const uint32_t jt_step = n_sg << 1;
		tp += static_cast<uint64_t>(sg) * w_words;
		uint32_t jt = sg;

		if constexpr (CODE == FITQ_CODE_T4) {
			const uint32_t fi0 = 16u + (step0 >> 2);
			const uint32_t fi1 = fi0 + 8u;
			const uint32_t fsh = cg << 1;
			for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
				const uint32_t *tp1  = tp + step1_w;
				const uint32_t  a0_0 = tp[wi0];
				const uint32_t  a1_0 = tp[wi1];
				const uint32_t  b0_0 = (bo == 0u) ? 0u : tp[wn0];
				const uint32_t  b1_0 = (bo == 0u) ? 0u : tp[wn1];
				const uint32_t  f0_0 = tp[fi0];
				const uint32_t  f1_0 = tp[fi1];
				const float4    xv0  = x4[(jt << 2) | cg];
				const uint32_t  a0_1 = tp1[wi0];
				const uint32_t  a1_1 = tp1[wi1];
				const uint32_t  b0_1 = (bo == 0u) ? 0u : tp1[wn0];
				const uint32_t  b1_1 = (bo == 0u) ? 0u : tp1[wn1];
				const uint32_t  f0_1 = tp1[fi0];
				const uint32_t  f1_1 = tp1[fi1];
				const float4    xv1  = x4[((jt + n_sg) << 2) | cg];

				const uint32_t x0_0 = (bo == 0u) ? a0_0 : ((a0_0 << bo) | (b0_0 >> rsh));
				acc0 = fitq_fma_u8x4(xv0, fitq_swar_q3_coarse(x0_0, k0_c, k1_c) + (((f0_0 >> fsh) & 0x03030303u) << 2), centre, acc0);
				const uint32_t x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
				acc1 = fitq_fma_u8x4(xv0, fitq_swar_q3_coarse(x1_0, k0_c, k1_c) + (((f1_0 >> fsh) & 0x03030303u) << 2), centre, acc1);
				const uint32_t x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
				acc0 = fitq_fma_u8x4(xv1, fitq_swar_q3_coarse(x0_1, k0_c, k1_c) + (((f0_1 >> fsh) & 0x03030303u) << 2), centre, acc0);
				const uint32_t x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
				acc1 = fitq_fma_u8x4(xv1, fitq_swar_q3_coarse(x1_1, k0_c, k1_c) + (((f1_1 >> fsh) & 0x03030303u) << 2), centre, acc1);
			}
			if (jt < n_ktiles) {
				const uint32_t a0 = tp[wi0];
				const uint32_t a1 = tp[wi1];
				const uint32_t x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
				const uint32_t x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
				const float4   xv = x4[(jt << 2) | cg];
				acc0 = fitq_fma_u8x4(xv, fitq_swar_q3_coarse(x0, k0_c, k1_c) + (((tp[fi0] >> fsh) & 0x03030303u) << 2), centre, acc0);
				acc1 = fitq_fma_u8x4(xv, fitq_swar_q3_coarse(x1, k0_c, k1_c) + (((tp[fi1] >> fsh) & 0x03030303u) << 2), centre, acc1);
			}
			return make_float2(acc0, acc1);
		} else if constexpr (CODE == FITQ_CODE_T5) {
			const FitqHipT5FinePlan fp     = fitq_t5_fine_plan(step0);
			const uint32_t          fi0_r1 = fp.fi0 + 12u;
			const uint32_t          fi1_r1 = fp.fi1 + 12u;
			for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
				const uint32_t *tp1  = tp + step1_w;
				const uint32_t  a0_0 = tp[wi0];
				const uint32_t  a1_0 = tp[wi1];
				const uint32_t  b0_0 = (bo == 0u) ? 0u : tp[wn0];
				const uint32_t  b1_0 = (bo == 0u) ? 0u : tp[wn1];
				const uint32_t  f0a  = tp[fp.fi0];
				const uint32_t  f0b  = fp.two_words ? tp[fp.fi1] : 0u;
				const uint32_t  f1a  = tp[fi0_r1];
				const uint32_t  f1b  = fp.two_words ? tp[fi1_r1] : 0u;
				const float4    xv0  = x4[(jt << 2) | cg];
				const uint32_t  a0_1 = tp1[wi0];
				const uint32_t  a1_1 = tp1[wi1];
				const uint32_t  b0_1 = (bo == 0u) ? 0u : tp1[wn0];
				const uint32_t  b1_1 = (bo == 0u) ? 0u : tp1[wn1];
				const uint32_t  g0a  = tp1[fp.fi0];
				const uint32_t  g0b  = fp.two_words ? tp1[fp.fi1] : 0u;
				const uint32_t  g1a  = tp1[fi0_r1];
				const uint32_t  g1b  = fp.two_words ? tp1[fi1_r1] : 0u;
				const float4    xv1  = x4[((jt + n_sg) << 2) | cg];

				const uint32_t x0_0  = (bo == 0u) ? a0_0 : ((a0_0 << bo) | (b0_0 >> rsh));
				const uint32_t fv0_0 = ((f0a >> fp.sh0) & fp.m0) | (fp.two_words ? ((f0b >> fp.sh1) & fp.m1) : 0u);
				acc0 = fitq_fma_u8x4(xv0, (fitq_swar_q3_coarse(x0_0, k0_c, k1_c) << 2) + 7u * fv0_0, centre, acc0);

				const uint32_t x1_0  = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
				const uint32_t fv1_0 = ((f1a >> fp.sh0) & fp.m0) | (fp.two_words ? ((f1b >> fp.sh1) & fp.m1) : 0u);
				acc1 = fitq_fma_u8x4(xv0, (fitq_swar_q3_coarse(x1_0, k0_c, k1_c) << 2) + 7u * fv1_0, centre, acc1);

				const uint32_t x0_1  = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
				const uint32_t fv0_1 = ((g0a >> fp.sh0) & fp.m0) | (fp.two_words ? ((g0b >> fp.sh1) & fp.m1) : 0u);
				acc0 = fitq_fma_u8x4(xv1, (fitq_swar_q3_coarse(x0_1, k0_c, k1_c) << 2) + 7u * fv0_1, centre, acc0);

				const uint32_t x1_1  = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
				const uint32_t fv1_1 = ((g1a >> fp.sh0) & fp.m0) | (fp.two_words ? ((g1b >> fp.sh1) & fp.m1) : 0u);
				acc1 = fitq_fma_u8x4(xv1, (fitq_swar_q3_coarse(x1_1, k0_c, k1_c) << 2) + 7u * fv1_1, centre, acc1);
			}
			if (jt < n_ktiles) {
				const uint32_t a0  = tp[wi0];
				const uint32_t a1  = tp[wi1];
				const uint32_t x0  = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
				const uint32_t x1  = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
				const float4   xv  = x4[(jt << 2) | cg];
				uint32_t       fv0 = (tp[fp.fi0] >> fp.sh0) & fp.m0;
				if (fp.two_words) fv0 |= (tp[fp.fi1] >> fp.sh1) & fp.m1;
				acc0 = fitq_fma_u8x4(xv, (fitq_swar_q3_coarse(x0, k0_c, k1_c) << 2) + 7u * fv0, centre, acc0);
				uint32_t       fv1 = (tp[fi0_r1] >> fp.sh0) & fp.m0;
				if (fp.two_words) fv1 |= (tp[fi1_r1] >> fp.sh1) & fp.m1;
				acc1 = fitq_fma_u8x4(xv, (fitq_swar_q3_coarse(x1, k0_c, k1_c) << 2) + 7u * fv1, centre, acc1);
			}
			return make_float2(acc0, acc1);
		} else {
			/* FITQ_CODE_T6 */
			const uint32_t fi0 = 16u + (step0 >> 1);
			const uint32_t fi1 = fi0 + 16u;
			const uint32_t fsh = (step0 & 1u) << 2;
			for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
				const uint32_t *tp1  = tp + step1_w;
				const uint32_t  a0_0 = tp[wi0];
				const uint32_t  a1_0 = tp[wi1];
				const uint32_t  b0_0 = (bo == 0u) ? 0u : tp[wn0];
				const uint32_t  b1_0 = (bo == 0u) ? 0u : tp[wn1];
				const uint32_t  f0_0 = tp[fi0];
				const uint32_t  f1_0 = tp[fi1];
				const float4    xv0  = x4[(jt << 2) | cg];
				const uint32_t  a0_1 = tp1[wi0];
				const uint32_t  a1_1 = tp1[wi1];
				const uint32_t  b0_1 = (bo == 0u) ? 0u : tp1[wn0];
				const uint32_t  b1_1 = (bo == 0u) ? 0u : tp1[wn1];
				const uint32_t  f0_1 = tp1[fi0];
				const uint32_t  f1_1 = tp1[fi1];
				const float4    xv1  = x4[((jt + n_sg) << 2) | cg];

				const uint32_t x0_0 = (bo == 0u) ? a0_0 : ((a0_0 << bo) | (b0_0 >> rsh));
				acc0 = fitq_fma_u8x4(xv0, (fitq_swar_q3_coarse(x0_0, k0_c, k1_c) << 2) + 3u * ((f0_0 >> fsh) & 0x0F0F0F0Fu), centre, acc0);
				const uint32_t x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
				acc1 = fitq_fma_u8x4(xv0, (fitq_swar_q3_coarse(x1_0, k0_c, k1_c) << 2) + 3u * ((f1_0 >> fsh) & 0x0F0F0F0Fu), centre, acc1);
				const uint32_t x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
				acc0 = fitq_fma_u8x4(xv1, (fitq_swar_q3_coarse(x0_1, k0_c, k1_c) << 2) + 3u * ((f0_1 >> fsh) & 0x0F0F0F0Fu), centre, acc0);
				const uint32_t x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
				acc1 = fitq_fma_u8x4(xv1, (fitq_swar_q3_coarse(x1_1, k0_c, k1_c) << 2) + 3u * ((f1_1 >> fsh) & 0x0F0F0F0Fu), centre, acc1);
			}
			if (jt < n_ktiles) {
				const uint32_t a0 = tp[wi0];
				const uint32_t a1 = tp[wi1];
				const uint32_t x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
				const uint32_t x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
				const float4   xv = x4[(jt << 2) | cg];
				acc0 = fitq_fma_u8x4(xv, (fitq_swar_q3_coarse(x0, k0_c, k1_c) << 2) + 3u * ((tp[fi0] >> fsh) & 0x0F0F0F0Fu), centre, acc0);
				acc1 = fitq_fma_u8x4(xv, (fitq_swar_q3_coarse(x1, k0_c, k1_c) << 2) + 3u * ((tp[fi1] >> fsh) & 0x0F0F0F0Fu), centre, acc1);
			}
			return make_float2(acc0, acc1);
		}
	}
}

__device__ __forceinline__ void fitq_dot_16rows_wg(const uint8_t  *W,
						   const uint16_t *s_row,
						   const float    *x_rot,
						   float          *out_ptr,
						   const float    *bias,
						   uint32_t        add_bias_now,
						   uint32_t        row0,
						   uint32_t        out_row0,
						   uint32_t        K,
						   uint32_t        w_row_bytes,
						   uint32_t        kind,
						   uint32_t        code,
						   float           unit_f32,
						   uint32_t        w_words,
						   uint32_t        sg,
						   uint32_t        n_sg,
						   uint32_t        lane,
						   float          *sh_acc)
{
	const uint32_t local_r     = lane >> 2; /* 0..7 */
	const uint32_t cg          = lane & 3u; /* 0..3 */
	const uint32_t tid         = (sg << 5) | lane;
	const bool     x_aligned16 = (reinterpret_cast<uintptr_t>(x_rot) & 15u) == 0u;
	float2         acc         = make_float2(0.0f, 0.0f);

	if (kind == FITQ_KIND_PACKED) {
		const uint32_t  tr       = row0 >> 4;
		const uint32_t  step0    = (local_r << 2) | cg;
		const uint32_t  n_ktiles = K >> 4;
		const uint32_t *tp       = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(tr) * w_row_bytes);
		if (x_aligned16) {
			const float4 *x4 = reinterpret_cast<const float4 *>(x_rot);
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
			const float    centre  = fitq_centre_f32(code);
			const uint32_t step1   = step0 + 32u;
			const uint32_t step_w  = w_words * n_sg;
			tp += static_cast<uint64_t>(sg) * w_words;
			for (uint32_t jt = sg; jt < n_ktiles; jt += n_sg, tp += step_w) {
				const uint32_t qw0 = fitq_decode_tile_step(tp, code, step0);
				const uint32_t qw1 = fitq_decode_tile_step(tp, code, step1);
				const uint32_t k   = (jt << 4) + (cg << 2);
				const float4   xv  = make_float4(x_rot[k + 0u], x_rot[k + 1u], x_rot[k + 2u], x_rot[k + 3u]);
				acc.x = fitq_fma_u8x4(xv, qw0, centre, acc.x);
				acc.y = fitq_fma_u8x4(xv, qw1, centre, acc.y);
			}
		}
	} else {
		/* FITQ_KIND_PLAIN8: K % 16 == 0, R % 16 == 0, row_bytes == K */
		const uint32_t r0      = row0 + local_r;
		const uint32_t r1      = r0 + 8u;
		const uchar4  *rp4_0   = reinterpret_cast<const uchar4 *>(W + static_cast<uint64_t>(r0) * w_row_bytes);
		const uchar4  *rp4_1   = reinterpret_cast<const uchar4 *>(W + static_cast<uint64_t>(r1) * w_row_bytes);
		const uint32_t n_vec4  = K >> 2;
		const uint32_t g_step1 = n_sg << 2;
		const uint32_t g_step2 = g_step1 << 1;
		if (x_aligned16) {
			const float4 *x4 = reinterpret_cast<const float4 *>(x_rot);
			uint32_t      g  = (sg << 2) | cg;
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
		} else {
			for (uint32_t g = (sg << 2) | cg; g < n_vec4; g += g_step1) {
				const uchar4   u0 = rp4_0[g];
				const uchar4   u1 = rp4_1[g];
				const uint32_t k  = g << 2;
				const float4   xv = make_float4(x_rot[k + 0u], x_rot[k + 1u], x_rot[k + 2u], x_rot[k + 3u]);
				acc.x = fitq_fma_plain8x4(xv, u0, acc.x);
				acc.y = fitq_fma_plain8x4(xv, u1, acc.y);
			}
		}
	}

	acc.x = wave32_sum4(acc.x);
	acc.y = wave32_sum4(acc.y);
	if (n_sg == 1u) {
		if (cg == 0u) {
			const uint32_t r0 = row0 + local_r;
			const uint32_t r1 = r0 + 8u;
			float v0 = (kind == FITQ_KIND_PACKED)
					   ? ((acc.x * unit_f32) * f16_bits_to_f32(s_row[r0]))
					   : (acc.x * f16_bits_to_f32(s_row[r0]));
			float v1 = (kind == FITQ_KIND_PACKED)
					   ? ((acc.y * unit_f32) * f16_bits_to_f32(s_row[r1]))
					   : (acc.y * f16_bits_to_f32(s_row[r1]));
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
	__syncthreads();
	if (tid < 16u) {
		float sum = sh_acc[tid];
		for (uint32_t s = 1u; s < n_sg; s++)
			sum += sh_acc[(s << 4) | tid];
		const uint32_t r = row0 + tid;
		float          v = (kind == FITQ_KIND_PACKED)
					   ? ((sum * unit_f32) * f16_bits_to_f32(s_row[r]))
					   : (sum * f16_bits_to_f32(s_row[r]));
		if (add_bias_now != 0u)
			v += bias[r];
		out_ptr[out_row0 + tid] = v;
	}
}

__device__ __forceinline__ float fitq_dot_row_wave32(const uint8_t  *W,
						     const uint16_t *s_row,
						     const float    *x_rot,
						     uint32_t        row,
						     uint32_t        K,
						     uint32_t        w_row_bytes,
						     uint32_t        kind,
						     uint32_t        code,
						     float           unit_f32,
						     uint32_t        w_words,
						     uint32_t        lane)
{
	const float sr = f16_bits_to_f32(s_row[row]);
	if (kind == FITQ_KIND_INT8ROW) {
		const uint8_t *rp  = W + static_cast<uint64_t>(row) * w_row_bytes;
		float          acc = 0.0f;
		if ((w_row_bytes & 3u) == 0u && (K & 3u) == 0u) {
			const uchar4  *rp4 = reinterpret_cast<const uchar4 *>(rp);
			const uint32_t n4  = K >> 2;
			for (uint32_t g = lane; g < n4; g += 32u) {
				const uchar4   u4 = rp4[g];
				const uint32_t k  = g << 2;
				acc = fmaf(x_rot[k + 0u], static_cast<float>(static_cast<int32_t>(u4.x) - 128), acc);
				acc = fmaf(x_rot[k + 1u], static_cast<float>(static_cast<int32_t>(u4.y) - 128), acc);
				acc = fmaf(x_rot[k + 2u], static_cast<float>(static_cast<int32_t>(u4.z) - 128), acc);
				acc = fmaf(x_rot[k + 3u], static_cast<float>(static_cast<int32_t>(u4.w) - 128), acc);
			}
		} else {
			for (uint32_t k = lane * 4u; k < K; k += 128u) {
				if (k + 3u < K) {
					acc = fmaf(x_rot[k + 0u], static_cast<float>(static_cast<int32_t>(rp[k + 0u]) - 128), acc);
					acc = fmaf(x_rot[k + 1u], static_cast<float>(static_cast<int32_t>(rp[k + 1u]) - 128), acc);
					acc = fmaf(x_rot[k + 2u], static_cast<float>(static_cast<int32_t>(rp[k + 2u]) - 128), acc);
					acc = fmaf(x_rot[k + 3u], static_cast<float>(static_cast<int32_t>(rp[k + 3u]) - 128), acc);
				} else {
					for (uint32_t kk = k; kk < K; kk++)
						acc = fmaf(x_rot[kk], static_cast<float>(static_cast<int32_t>(rp[kk]) - 128), acc);
				}
			}
		}
		return wave32_sum(acc) * sr;
	}

	const float centre = fitq_centre_f32(code);
	/* FITQ_KIND_PACKEDROW (Packed & Plain8 take the 16-row path in matmul_fitq_gemv). */
	const uint32_t *rw          = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(row) * w_row_bytes);
	const uint32_t  total_steps = K >> 2;
	float           acc         = 0.0f;
	for (uint32_t g = lane; g < total_steps; g += 32u) {
		const uint32_t  k           = g << 2;
		const uint32_t  piece_idx   = k >> 8;
		const uint32_t  in_piece    = k & 255u;
		const uint32_t  piece_start = piece_idx << 8;
		const uint32_t  piece_vals  = min(256u, K - piece_start);
		const uint32_t *wp          = rw + static_cast<uint64_t>(piece_idx) * w_words;
		const uint32_t  step        = in_piece >> 2;
		const uint32_t  qw          = (piece_vals == 256u)
						      ? fitq_decode_tile_step(wp, code, step)
						      : fitq_decode_ring_step(wp, code, piece_vals, step);
		acc = fmaf(x_rot[k + 0u], static_cast<float>(qw & 0xFFu)         - centre, acc);
		acc = fmaf(x_rot[k + 1u], static_cast<float>((qw >> 8) & 0xFFu)  - centre, acc);
		acc = fmaf(x_rot[k + 2u], static_cast<float>((qw >> 16) & 0xFFu) - centre, acc);
		acc = fmaf(x_rot[k + 3u], static_cast<float>((qw >> 24) & 0xFFu) - centre, acc);
	}
	return (wave32_sum(acc) * unit_f32) * sr;
}

#endif /* CINDER_QUANT_FITQ_DOT_HIP */
