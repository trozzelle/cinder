/*
 * Cinder: kernels/hip/quant/ggml_decode_super.hip
 *
 * GGML 256-element low-bit super-block lane decoders and Wave32 super-block dot/embed helpers.
 */
#ifndef CINDER_GGML_DECODE_SUPER_HIP
#define CINDER_GGML_DECODE_SUPER_HIP

#include "hip/core/hip_common.hip"

template <uint32_t QTYPE>
static constexpr uint64_t kSuperBlockBytes = (QTYPE == GGML_Q2_K)                        ? 84ull  :
					     (QTYPE == GGML_Q3_K || QTYPE == GGML_IQ3_S) ? 110ull :
					     (QTYPE == GGML_IQ3_XXS)                     ? 98ull  :
					     (QTYPE == GGML_IQ4_XS)                      ? 136ull :
					     (QTYPE == GGML_IQ2_XXS || QTYPE == GGML_TQ2_0) ? 66ull :
					     (QTYPE == GGML_IQ2_XS)                      ? 74ull  :
					     (QTYPE == GGML_IQ1_S)                       ? 50ull  :
					     (QTYPE == GGML_IQ2_S)                       ? 82ull  :
					     (QTYPE == GGML_IQ1_M)                       ? 56ull  :
					     (QTYPE == GGML_TQ1_0)                       ? 54ull  : 0ull;

/*
 * A lane's 8 elements form kLaneRuns<QTYPE> runs of 8 / kLaneRuns<QTYPE> consecutive elements; slot
 * run * run_len + i of ggml_lane_decode8 is element ggml_lane_run_off(lane, run) + i of the block.
 *   Q2_K, Q3_K, TQ2_0  4 runs of 2: the qs byte pair 2 * lane, one 2-bit field (j = run) per run
 *   IQ4_XS             2 runs of 4: the qs bytes 4 * lane, low nibbles then high nibbles
 *   IQ2_*, IQ3_*, IQ1_*, TQ1_0  1 run of 8: group of 8 consecutive elements `lane << 3`
 */
template <uint32_t QTYPE>
static constexpr uint32_t kLaneRuns = (QTYPE == GGML_Q2_K || QTYPE == GGML_Q3_K || QTYPE == GGML_TQ2_0) ? 4u :
				      (QTYPE == GGML_IQ4_XS)                                            ? 2u : 1u;

template <uint32_t QTYPE>
__device__ __forceinline__ uint32_t ggml_lane_run_off(uint32_t lane, uint32_t run)
{
	if constexpr (QTYPE == GGML_Q2_K || QTYPE == GGML_Q3_K || QTYPE == GGML_TQ2_0) {
		/* element = 128 * n + 32 * j + 16 * half + 2 * (lane & 7), n = lane >> 4, half = (lane >> 3) & 1 */
		return ((lane >> 4) << 7) + (((lane >> 3) & 1u) << 4) + ((lane & 7u) << 1) + (run << 5);
	} else if constexpr (QTYPE == GGML_IQ4_XS) {
		/* element = 32 * (lane >> 2) + 4 * (lane & 3) + 16 * run */
		return ((lane >> 2) << 5) + ((lane & 3u) << 2) + (run << 4);
	} else {
		(void)run;
		return lane << 3;
	}
}

/* The lane's 8 activations of the super-block starting at xb, in slot order (xb is 16-byte aligned). */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_lane_load_x8(const float *xb, uint32_t lane, float (&x)[8])
{
	if constexpr (kLaneRuns<QTYPE> == 1u) {
		const float *p = xb + ggml_lane_run_off<QTYPE>(lane, 0u);
		const float4 a = *reinterpret_cast<const float4 *>(p);
		const float4 b = *reinterpret_cast<const float4 *>(p + 4u);
		x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
		x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
	} else if constexpr (kLaneRuns<QTYPE> == 2u) {
		const float4 a = *reinterpret_cast<const float4 *>(xb + ggml_lane_run_off<QTYPE>(lane, 0u));
		const float4 b = *reinterpret_cast<const float4 *>(xb + ggml_lane_run_off<QTYPE>(lane, 1u));
		x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
		x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
	} else {
		const float2 a = *reinterpret_cast<const float2 *>(xb + ggml_lane_run_off<QTYPE>(lane, 0u));
		const float2 b = *reinterpret_cast<const float2 *>(xb + ggml_lane_run_off<QTYPE>(lane, 1u));
		const float2 c = *reinterpret_cast<const float2 *>(xb + ggml_lane_run_off<QTYPE>(lane, 2u));
		const float2 d = *reinterpret_cast<const float2 *>(xb + ggml_lane_run_off<QTYPE>(lane, 3u));
		x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y;
		x[4] = c.x; x[5] = c.y; x[6] = d.x; x[7] = d.y;
	}
}

/* Scatter the lane's 8 decoded weights to the super-block starting at dstb (slot order -> element order). */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_lane_store8(float *dstb, uint32_t lane, const float (&w)[8])
{
	constexpr uint32_t kRunLen = 8u / kLaneRuns<QTYPE>;
#pragma unroll
	for (uint32_t r = 0u; r < kLaneRuns<QTYPE>; r++) {
		float *p = dstb + ggml_lane_run_off<QTYPE>(lane, r);
#pragma unroll
		for (uint32_t i = 0u; i < kRunLen; i++)
			p[i] = w[r * kRunLen + i];
	}
}

/* Q3_K: 6-bit scale (before the -32 bias) of 16-element group g from the 12 packed scale bytes. */
__device__ __forceinline__ int32_t ggml_q3k_scale6(const uint8_t *raw, uint32_t g)
{
	const uint32_t grp = g >> 2;
	const uint32_t j   = g & 3u;
	const uint32_t lo  = (raw[((grp & 1u) << 2) + j] >> ((grp >> 1) << 2)) & 0x0Fu;
	const uint32_t hi  = (raw[8u + j] >> (grp << 1)) & 3u;
	return static_cast<int32_t>(lo | (hi << 4));
}

/* IQ4_XS: 6-bit scale (before the -32 bias) of 32-element sub-block ib (scales_l nibble | scales_h pair << 4). */
__device__ __forceinline__ int32_t ggml_iq4xs_scale6(const uint8_t *blk, uint32_t ib)
{
	const uint32_t lo = (blk[4u + (ib >> 1)] >> ((ib & 1u) << 2)) & 0x0Fu;
	const uint32_t hi = (static_cast<uint32_t>(read_u16_le(blk + 2u)) >> (ib << 1)) & 3u;
	return static_cast<int32_t>(lo | (hi << 4));
}

/*
 * One IQ3 group of 8 elements: codebook entries g1 (elements 0..3) and g2 (elements 4..7), four unsigned
 * byte magnitudes each, scaled by db and negated where the matching bit of `signs` is set.
 */
__device__ __forceinline__ void ggml_iq3_group8(uint32_t g1, uint32_t g2, uint32_t signs, float db, float *w)
{
#pragma unroll
	for (uint32_t j = 0u; j < 4u; j++) {
		const float a = db * static_cast<float>((g1 >> (8u * j)) & 0xFFu);
		const float b = db * static_cast<float>((g2 >> (8u * j)) & 0xFFu);
		w[j]      = (((signs >> j) & 1u) != 0u) ? -a : a;
		w[j + 4u] = (((signs >> (j + 4u)) & 1u) != 0u) ? -b : b;
	}
}

__device__ __forceinline__ void ggml_iq2_group8(uint64_t grid, uint32_t signs, float db, float *w)
{
#pragma unroll
	for (uint32_t j = 0u; j < 8u; j++) {
		const float a = db * static_cast<float>((grid >> (8u * j)) & 0xFFu);
		w[j]          = (((signs >> j) & 1u) != 0u) ? -a : a;
	}
}

__device__ __forceinline__ void ggml_iq1_group8(uint16_t gw, float dl, float delta, float *w)
{
#pragma unroll
	for (uint32_t j = 0u; j < 8u; j++) {
		const float g = static_cast<float>(static_cast<int32_t>((gw >> (2u * j)) & 3u) - 1);
		w[j]          = dl * (g + delta);
	}
}

__device__ __forceinline__ float ggml_iq1m_d(const uint8_t *blk)
{
	const uint16_t sc0   = read_u16_le(blk + 48u);
	const uint16_t sc1   = read_u16_le(blk + 50u);
	const uint16_t sc2   = read_u16_le(blk + 52u);
	const uint16_t sc3   = read_u16_le(blk + 54u);
	const uint16_t d_u16 = static_cast<uint16_t>((sc0 >> 12) |
						     ((sc1 >> 8) & 0x00F0u) |
						     ((sc2 >> 4) & 0x0F00u) |
						     (sc3 & 0xF000u));
	return f16_bits_to_f32(d_u16);
}

__device__ __forceinline__ float ggml_tq1_elem(uint8_t byte_val, uint8_t pow3, float d)
{
	const uint8_t q  = static_cast<uint8_t>(byte_val * pow3);
	const int32_t xi = static_cast<int32_t>((static_cast<uint32_t>(q) * 3u) >> 8);
	return static_cast<float>(xi - 1) * d;
}

/*
 * Dequantize the 8 weights this lane owns in one 256-element super-block (blk points at its first byte)
 * with the exact arithmetic of the CPU reference (dequantize_row in engine/ggml_dequant.cpp), in slot order.
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_lane_decode8(const uint8_t *blk, uint32_t lane, float (&w)[8])
{
	if constexpr (QTYPE == GGML_Q2_K) {
		/* scales[16] (scale | min << 4) | qs[64] | fp16 d | fp16 dmin; the lane owns the qs byte pair 2 * lane */
		const float    d    = read_f16_le(blk + 80u);
		const float    dmin = read_f16_le(blk + 82u);
		const uint32_t sg   = (lane >> 4) * 8u + ((lane >> 3) & 1u); /* scale group of run 0; run j adds 2 * j */
		const uint32_t q16  = read_u16_le(blk + 16u + 2u * lane);
#pragma unroll
		for (uint32_t j = 0u; j < 4u; j++) {
			const uint32_t sc = blk[sg + 2u * j];
			const float    dl = d * static_cast<float>(sc & 0x0Fu);
			const float    ml = dmin * static_cast<float>(sc >> 4);
			w[2u * j]      = dl * static_cast<float>((q16 >> (2u * j)) & 3u) - ml;
			w[2u * j + 1u] = dl * static_cast<float>((q16 >> (8u + 2u * j)) & 3u) - ml;
		}
	} else if constexpr (QTYPE == GGML_Q3_K) {
		/* hmask[32] | qs[64] | scales[12] (16 x 6-bit, biased by 32) | fp16 d; the lane owns the qs byte pair
		 * 2 * lane and the hmask bytes of the same 16-element positions */
		const float    d   = read_f16_le(blk + 108u);
		const uint32_t sg  = (lane >> 4) * 8u + ((lane >> 3) & 1u);
		const uint32_t hb  = (lane >> 4) * 4u; /* hmask bit of run 0; run j adds j */
		const uint32_t q16 = read_u16_le(blk + 32u + 2u * lane);
		const uint32_t h16 = read_u16_le(blk + 2u * (lane & 15u));
#pragma unroll
		for (uint32_t j = 0u; j < 4u; j++) {
			const float   dl = d * static_cast<float>(ggml_q3k_scale6(blk + 96u, sg + 2u * j) - 32);
			const int32_t qa = static_cast<int32_t>((q16 >> (2u * j)) & 3u) -
					   ((((h16 >> (hb + j)) & 1u) != 0u) ? 0 : 4);
			const int32_t qb = static_cast<int32_t>((q16 >> (8u + 2u * j)) & 3u) -
					   ((((h16 >> (8u + hb + j)) & 1u) != 0u) ? 0 : 4);
			w[2u * j]      = dl * static_cast<float>(qa);
			w[2u * j + 1u] = dl * static_cast<float>(qb);
		}
	} else if constexpr (QTYPE == GGML_IQ4_XS) {
		/* fp16 d | u16 scales_h | scales_l[4] | qs[128]; the lane owns the qs bytes 4 * lane + {0..3} of sub-block lane >> 2 */
		const float    dl = read_f16_le(blk) * static_cast<float>(ggml_iq4xs_scale6(blk, lane >> 2) - 32);
		const uint32_t q4 = read_u32_le(blk + 8u + 4u * lane);
#pragma unroll
		for (uint32_t k = 0u; k < 4u; k++) {
			w[k]      = dl * static_cast<float>(kvalues_iq4nl[(q4 >> (8u * k)) & 0x0Fu]);
			w[k + 4u] = dl * static_cast<float>(kvalues_iq4nl[(q4 >> (8u * k + 4u)) & 0x0Fu]);
		}
	} else if constexpr (QTYPE == GGML_IQ3_XXS) {
		/* fp16 d | qs[64] codebook indices | 8 x u32 (4 x 7-bit sign index | 4-bit scale << 28); the lane owns
		 * group l = lane & 3 of sub-block lane >> 2: qs bytes 2 * lane + {0, 1} */
		const uint32_t q16   = read_u16_le(blk + 2u + 2u * lane);
		const uint32_t aux32 = read_u32_le(blk + 66u + 4u * (lane >> 2));
		const float    db    = read_f16_le(blk) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
		const uint32_t signs = kIqSigns[(aux32 >> (7u * (lane & 3u))) & 127u];
		ggml_iq3_group8(kIq3xxsGrid[q16 & 0xFFu], kIq3xxsGrid[q16 >> 8], signs, db, w);
	} else if constexpr (QTYPE == GGML_IQ3_S) {
		/* fp16 d | qs[64] | qh[8] (9th codebook-index bits) | signs[32] | scales[4] (two 4-bit scales each);
		 * the lane owns group l = lane & 3 of sub-block sb = lane >> 2: qs bytes 2 * lane + {0, 1}, signs[lane] */
		const uint32_t sb    = lane >> 2;
		const uint32_t l     = lane & 3u;
		const uint32_t q16   = read_u16_le(blk + 2u + 2u * lane);
		const uint32_t high  = blk[66u + sb];
		const uint32_t signs = blk[74u + lane];
		const uint32_t nib   = (blk[106u + (sb >> 1)] >> (4u * (sb & 1u))) & 0x0Fu;
		const float    db    = read_f16_le(blk) * static_cast<float>(1u + 2u * nib);
		const uint32_t i1    = (q16 & 0xFFu) | ((high << (8u - 2u * l)) & 256u);
		const uint32_t i2    = (q16 >> 8) | ((high << (7u - 2u * l)) & 256u);
		ggml_iq3_group8(kIq3sGrid[i1], kIq3sGrid[i2], signs, db, w);
	} else if constexpr (QTYPE == GGML_IQ2_XXS) {
		const uint32_t ib32  = lane >> 2;
		const uint32_t l     = lane & 3u;
		const uint32_t aux0  = read_u32_le(blk + 2u + 8u * ib32);
		const uint32_t aux1  = read_u32_le(blk + 6u + 8u * ib32);
		const float    db    = read_f16_le(blk) * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
		const uint64_t grid  = kIq2xxsGrid[(aux0 >> (8u * l)) & 0xFFu];
		const uint32_t signs = kIqSigns[(aux1 >> (7u * l)) & 127u];
		ggml_iq2_group8(grid, signs, db, w);
	} else if constexpr (QTYPE == GGML_IQ2_XS) {
		const uint32_t ib32   = lane >> 2;
		const uint32_t l      = lane & 3u;
		const uint32_t sc     = blk[66u + ib32];
		const uint32_t sc_nib = (l < 2u) ? (sc & 0x0Fu) : (sc >> 4);
		const float    db     = read_f16_le(blk) * (0.5f + static_cast<float>(sc_nib)) * 0.25f;
		const uint32_t q      = read_u16_le(blk + 2u + 2u * lane);
		ggml_iq2_group8(kIq2xsGrid[q & 511u], kIqSigns[q >> 9], db, w);
	} else if constexpr (QTYPE == GGML_IQ2_S) {
		const uint32_t ib32   = lane >> 2;
		const uint32_t l      = lane & 3u;
		const uint32_t sc     = blk[74u + ib32];
		const uint32_t sc_nib = (l < 2u) ? (sc & 0x0Fu) : (sc >> 4);
		const float    db     = read_f16_le(blk) * (0.5f + static_cast<float>(sc_nib)) * 0.25f;
		const uint32_t idx    = static_cast<uint32_t>(blk[2u + lane]) |
					((static_cast<uint32_t>(blk[66u + ib32]) << (8u - 2u * l)) & 0x300u);
		ggml_iq2_group8(kIq2sGrid[idx], blk[34u + lane], db, w);
	} else if constexpr (QTYPE == GGML_IQ1_S) {
		const uint32_t ib    = lane >> 2;
		const uint32_t l     = lane & 3u;
		const uint32_t h     = read_u16_le(blk + 34u + 2u * ib);
		const float    dl    = read_f16_le(blk) * static_cast<float>(2u * ((h >> 12) & 7u) + 1u);
		const float    delta = ((h & 0x8000u) != 0u) ? -0.125f : 0.125f;
		const uint32_t idx   = static_cast<uint32_t>(blk[2u + lane]) | (((h >> (3u * l)) & 7u) << 8);
		ggml_iq1_group8(kIq1sGrid[idx], dl, delta, w);
	} else if constexpr (QTYPE == GGML_IQ1_M) {
		const uint32_t ib     = lane >> 2;
		const uint32_t l      = lane & 3u;
		const float    d      = ggml_iq1m_d(blk);
		const uint32_t sw     = read_u16_le(blk + 48u + 2u * (ib >> 1));
		const uint32_t shift  = 6u * (ib & 1u) + ((l >= 2u) ? 3u : 0u);
		const float    dl     = d * static_cast<float>(2u * ((sw >> shift) & 7u) + 1u);
		const uint32_t qh_b   = blk[32u + (lane >> 1)];
		const uint32_t qh_nib = (qh_b >> (4u * (lane & 1u))) & 0x0Fu;
		const uint32_t idx    = static_cast<uint32_t>(blk[lane]) | ((qh_nib & 7u) << 8);
		const float    delta  = ((qh_nib & 8u) != 0u) ? -0.125f : 0.125f;
		ggml_iq1_group8(kIq1sGrid[idx], dl, delta, w);
	} else if constexpr (QTYPE == GGML_TQ1_0) {
		constexpr uint8_t kPow3[5] = {1u, 3u, 9u, 27u, 81u};
		const float       d        = read_f16_le(blk + 52u);
		if (lane < 20u) {
			const uint8_t  pow3 = kPow3[lane >> 2];
			const uint8_t *qp   = blk + ((lane & 3u) << 3);
#pragma unroll
			for (uint32_t j = 0u; j < 8u; j++)
				w[j] = ggml_tq1_elem(qp[j], pow3, d);
		} else if (lane < 30u) {
			const uint32_t t    = lane - 20u;
			const uint8_t  pow3 = kPow3[t >> 1];
			const uint8_t *qp   = blk + 32u + ((t & 1u) << 3);
#pragma unroll
			for (uint32_t j = 0u; j < 8u; j++)
				w[j] = ggml_tq1_elem(qp[j], pow3, d);
		} else {
			const uint32_t n0    = (lane - 30u) * 2u;
			const uint8_t  pow3a = kPow3[n0];
			const uint8_t  pow3b = kPow3[n0 + 1u];
			const uint8_t *qh    = blk + 48u;
#pragma unroll
			for (uint32_t j = 0u; j < 4u; j++) {
				w[j]      = ggml_tq1_elem(qh[j], pow3a, d);
				w[j + 4u] = ggml_tq1_elem(qh[j], pow3b, d);
			}
		}
	} else if constexpr (QTYPE == GGML_TQ2_0) {
		const float    d   = read_f16_le(blk + 64u);
		const uint32_t q16 = read_u16_le(blk + 2u * lane);
#pragma unroll
		for (uint32_t j = 0u; j < 4u; j++) {
			const int32_t qa = static_cast<int32_t>((q16 >> (2u * j)) & 3u) - 1;
			const int32_t qb = static_cast<int32_t>((q16 >> (8u + 2u * j)) & 3u) - 1;
			w[2u * j]        = static_cast<float>(qa) * d;
			w[2u * j + 1u]   = static_cast<float>(qb) * d;
		}
	} else {
		static_assert(QTYPE == GGML_TQ2_0, "ggml_lane_decode8: not a K-/I-/T-quant super-block format");
	}
}

/* Wave32 dot product of one weight row (K elements, K % 256 == 0) with x; valid in lane 0. */
template <uint32_t QTYPE>
__device__ __forceinline__ float ggml_super_dot_wave32(const float   *x,
						       const uint8_t *wr,
						       uint32_t       K,
						       uint32_t       lane)
{
	const uint32_t nb = K >> 8;
	float sum = 0.0f;
	for (uint32_t b = 0u; b < nb; b++) {
		float w[8];
		float xv[8];
		ggml_lane_decode8<QTYPE>(wr + static_cast<uint64_t>(b) * kSuperBlockBytes<QTYPE>, lane, w);
		ggml_lane_load_x8<QTYPE>(x + (static_cast<uint64_t>(b) << 8), lane, xv);
#pragma unroll
		for (uint32_t s = 0u; s < 8u; s++)
			sum = fmaf(xv[s], w[s], sum);
	}
	return wave32_sum(sum);
}

/* embed_lookup of one super-block row: warp-strided blocks, one lane-decode per block. */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_embed_super_row(const uint8_t *row,
						     float         *dst,
						     uint32_t       d_model,
						     uint32_t       warp,
						     uint32_t       lane,
						     uint32_t       n_warps)
{
	const uint32_t nb = d_model >> 8;
	for (uint32_t b = warp; b < nb; b += n_warps) {
		float w[8];
		ggml_lane_decode8<QTYPE>(row + static_cast<uint64_t>(b) * kSuperBlockBytes<QTYPE>, lane, w);
		ggml_lane_store8<QTYPE>(dst + (static_cast<uint64_t>(b) << 8), lane, w);
	}
}

#endif /* CINDER_GGML_DECODE_SUPER_HIP */
