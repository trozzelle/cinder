/*
 * Cinder: kernels/hip/quant/quant_ggml_wmma_tile.hip
 *
 * GGML WMMA [64 x 32] LDS weight tile loader for RDNA 4 / CUDA.
 */
#ifndef CINDER_QUANT_GGML_WMMA_TILE_HIP
#define CINDER_QUANT_GGML_WMMA_TILE_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 4. Matrix-core (WMMA) dense GEMM + token-grouped MoE kernels (26 types)    */
/*    matmul_<type>_wmma, moe_grouped_gate_up_swiglu_<type>_wmma,             */
/*    moe_grouped_gate_up_situ_<type>_wmma and moe_grouped_down_<type>_wmma   */
/*    on 64 x 64 x 32 tiles with 128 threads (4 wave32s). BF16 weights run    */
/*    v_wmma_f32_16x16x16_bf16, every other type decodes into f16 and runs    */
/*    v_wmma_f32_16x16x16_f16. Activations are staged as FP32 -> f16/bf16;    */
/*    accumulation is FP32.                                                   */
/* -------------------------------------------------------------------------- */

template <uint32_t QTYPE>
struct GgmlWmmaElem {
	typedef gpu_f16 type;
};
template <>
struct GgmlWmmaElem<GGML_BF16> {
	typedef gpu_bf16 type;
};

/* 16 consecutive u16 elements at p, of which `avail` are valid; the rest read as 0. */
__device__ __forceinline__ void ggml_wmma_ld_u16x16(const uint16_t *p, uint32_t avail, uint32_t (&pk)[8])
{
	if (avail >= 16u && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
		const uint32_t *p32 = reinterpret_cast<const uint32_t *>(p);
#pragma unroll
		for (uint32_t j = 0u; j < 8u; j++)
			pk[j] = p32[j];
	} else {
#pragma unroll
		for (uint32_t j = 0u; j < 8u; j++) {
			const uint32_t lo = (2u * j < avail) ? p[2u * j] : 0u;
			const uint32_t hi = (2u * j + 1u < avail) ? p[2u * j + 1u] : 0u;
			pk[j]             = lo | (hi << 16);
		}
	}
}

/*
 * Stage B[n0 .. n0 + 64) x [k0, k0 + 32) of one weight matrix (rows of `row_bytes` bytes starting
 * at w) as sh_B[64][WMMA_LDS]. Thread (row = tid >> 1, kh = tid & 1) decodes the 16 elements
 * [k0 + 16 * kh, +16) of row n0 + row; rows >= n_valid and elements >= K are zero. Block formats
 * guarantee K % 32 == 0 (K % 256 == 0 for the K-/I-quants), so a BK step never straddles a block.
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_wmma_load_b_tile(typename GgmlWmmaElem<QTYPE>::type *sh_B,
						      const uint8_t *w,
						      uint32_t       row_bytes,
						      uint32_t       n0,
						      uint32_t       n_valid,
						      uint32_t       k0,
						      uint32_t       K,
						      uint32_t       tid)
{
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const uint32_t row = tid >> 1;
	const uint32_t kh  = tid & 1u;
	T             *dst = sh_B + row * WMMA_LDS + kh * 16u;
	const uint32_t n   = n0 + row;
	const uint32_t kb  = k0 + kh * 16u;
	if (n >= n_valid || kb >= K) {
		wmma_zero16<T>(dst);
		return;
	}
	const uint8_t *wr = w + static_cast<uint64_t>(n) * static_cast<uint64_t>(row_bytes);

	if constexpr (QTYPE == GGML_F32) {
		const float *wf = reinterpret_cast<const float *>(wr) + kb;
		float        v[16];
		if (kb + 16u <= K && (reinterpret_cast<uintptr_t>(wf) & 15u) == 0u) {
#pragma unroll
			for (uint32_t j = 0u; j < 4u; j++) {
				const float4 f = reinterpret_cast<const float4 *>(wf)[j];
				v[4u * j + 0u] = f.x;
				v[4u * j + 1u] = f.y;
				v[4u * j + 2u] = f.z;
				v[4u * j + 3u] = f.w;
			}
		} else {
#pragma unroll
			for (uint32_t e = 0u; e < 16u; e++)
				v[e] = (kb + e < K) ? wf[e] : 0.0f;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_F16 || QTYPE == GGML_BF16) {
		uint32_t pk[8];
		ggml_wmma_ld_u16x16(reinterpret_cast<const uint16_t *>(wr) + kb, K - kb, pk);
		wmma_store_pk16<T>(dst, pk);
	} else if constexpr (QTYPE == GGML_Q4_0 || QTYPE == GGML_IQ4_NL) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 18ull;
		const float    d   = read_f16_le(blk);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = blk[2u + e];
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			if constexpr (QTYPE == GGML_Q4_0)
				v[e] = d * static_cast<float>(static_cast<int32_t>(nib) - 8);
			else
				v[e] = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[nib]));
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q5_0) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 22ull;
		const float    d   = read_f16_le(blk);
		const uint32_t qh  = read_u32_le(blk + 2u);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = blk[6u + e];
			const uint32_t xh  = ((qh >> (e + 16u * kh)) & 1u) << 4;
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = d * (static_cast<float>(nib | xh) - 16.0f);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q5_1) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 24ull;
		const float    d   = read_f16_le(blk);
		const float    m   = read_f16_le(blk + 2u);
		const uint32_t qh  = read_u32_le(blk + 4u);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = blk[8u + e];
			const uint32_t xh  = ((qh >> (e + 16u * kh)) & 1u) << 4;
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = d * static_cast<float>(nib | xh) + m;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q8_0) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 34ull;
		const float    d   = read_f16_le(blk);
		const int8_t  *qs  = reinterpret_cast<const int8_t *>(blk + 2u + kh * 16u);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++)
			v[e] = d * static_cast<float>(qs[e]);
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q4_K) {
		/* 32-element step = one half of a 64-element group j: low (hi = 0) or high (hi = 1) nibbles */
		const uint32_t kk  = k0 & 255u;
		const uint32_t j   = kk >> 6;
		const uint32_t hi  = (kk >> 5) & 1u;
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 8) * 144ull;
		uint8_t        sc = 0, mn = 0;
		get_scale_min_k4(2u * j + hi, blk + 4u, sc, mn);
		const float    dd = read_f16_le(blk) * static_cast<float>(sc);
		const float    mm = read_f16_le(blk + 2u) * static_cast<float>(mn);
		const uint8_t *qs = blk + 16u + j * 32u + kh * 16u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = qs[e];
			const uint32_t nib = (hi != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = dd * static_cast<float>(nib) - mm;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q5_K) {
		const uint32_t kk  = k0 & 255u;
		const uint32_t j   = kk >> 6;
		const uint32_t hi  = (kk >> 5) & 1u;
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 8) * 176ull;
		uint8_t        sc = 0, mn = 0;
		get_scale_min_k4(2u * j + hi, blk + 4u, sc, mn);
		const float    dd = read_f16_le(blk) * static_cast<float>(sc);
		const float    mm = read_f16_le(blk + 2u) * static_cast<float>(mn);
		const uint8_t *qh = blk + 16u + kh * 16u;
		const uint8_t *qs = blk + 48u + j * 32u + kh * 16u;
		const uint32_t u  = (hi != 0u) ? (2u << (2u * j)) : (1u << (2u * j));
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = qs[e];
			const uint32_t nib = (hi != 0u) ? (q >> 4) : (q & 0x0Fu);
			const uint32_t q5  = nib + (((qh[e] & u) != 0u) ? 16u : 0u);
			v[e]               = dd * static_cast<float>(q5) - mm;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q6_K) {
		/* 32-element step = quarter qd of 128-element half n; lanes l = 16 * kh + e */
		const uint32_t kk  = k0 & 255u;
		const uint32_t n2  = kk >> 7;
		const uint32_t qd  = (kk >> 5) & 3u;
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 8) * 210ull;
		const uint8_t *ql  = blk + n2 * 64u + (((qd & 1u) != 0u) ? 32u : 0u) + kh * 16u;
		const uint8_t *qh  = blk + 128u + n2 * 32u + kh * 16u;
		const int8_t   sc  = reinterpret_cast<const int8_t *>(blk + 192u)[n2 * 8u + kh + 2u * qd];
		const float    ds  = read_f16_le(blk + 208u) * static_cast<float>(sc);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t lb  = ql[e];
			const uint32_t nib = (qd >= 2u) ? (lb >> 4) : (lb & 0x0Fu);
			const uint32_t h2  = (static_cast<uint32_t>(qh[e]) >> (2u * qd)) & 3u;
			v[e] = ds * static_cast<float>(static_cast<int32_t>(nib | (h2 << 4)) - 32);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_NVFP4) {
		/* A 16-element lane step is exactly one UE4M3 sub-block s of 64-element block kb >> 6 */
		const uint32_t s   = (kb >> 4) & 3u;
		const uint8_t *blk = wr + static_cast<uint64_t>(kb >> 6) * 36ull;
		const float    d   = ue4m3_to_f32(blk[s]);
		const uint8_t *qs  = blk + 4u + s * 8u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 8u; e++) {
			const uint32_t q = qs[e];
			v[e]      = d * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]);
			v[e + 8u] = d * static_cast<float>(kvalues_nvfp4[q >> 4]);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q2_K) {
		/* A 16-element lane step lies inside one 16-element scale group g of the super-block */
		const uint32_t eb  = kb & 255u;
		const uint32_t g   = eb >> 4;
		const uint32_t j   = (eb >> 5) & 3u;
		const uint8_t *blk = wr + static_cast<uint64_t>(kb >> 8) * 84ull;
		const uint32_t sc  = blk[g];
		const float    dl  = read_f16_le(blk + 80u) * static_cast<float>(sc & 0x0Fu);
		const float    ml  = read_f16_le(blk + 82u) * static_cast<float>(sc >> 4);
		const uint8_t *qp  = blk + 16u + (eb >> 7) * 32u + (g & 1u) * 16u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++)
			v[e] = dl * static_cast<float>((qp[e] >> (2u * j)) & 3u) - ml;
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q3_K) {
		const uint32_t eb  = kb & 255u;
		const uint32_t g   = eb >> 4;
		const uint32_t j   = (eb >> 5) & 3u;
		const uint8_t *blk = wr + static_cast<uint64_t>(kb >> 8) * 110ull;
		const float    dl  = read_f16_le(blk + 108u) * static_cast<float>(ggml_q3k_scale6(blk + 96u, g) - 32);
		const uint8_t *qp  = blk + 32u + (eb >> 7) * 32u + (g & 1u) * 16u;
		const uint8_t *hp  = blk + (g & 1u) * 16u;
		const uint32_t hb  = (eb >> 7) * 4u + j; /* hmask bit of this 2-bit field */
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const int32_t q3 = static_cast<int32_t>((qp[e] >> (2u * j)) & 3u) -
					   ((((hp[e] >> hb) & 1u) != 0u) ? 0 : 4);
			v[e] = dl * static_cast<float>(q3);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ4_XS) {
		/* A 16-element lane step is the low (hi = 0) or high (hi = 1) nibbles of sub-block ib */
		const uint32_t eb  = kb & 255u;
		const uint32_t ib  = eb >> 5;
		const uint32_t hi  = (eb >> 4) & 1u;
		const uint8_t *blk = wr + static_cast<uint64_t>(kb >> 8) * 136ull;
		const float    dl  = read_f16_le(blk) * static_cast<float>(ggml_iq4xs_scale6(blk, ib) - 32);
		const uint8_t *qs  = blk + 8u + ib * 16u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = qs[e];
			const uint32_t nib = (hi != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = dl * static_cast<float>(kvalues_iq4nl[nib]);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ3_XXS) {
		/* A 16-element lane step is the two 8-element groups l0, l0 + 1 of sub-block ib32 */
		const uint32_t eb    = kb & 255u;
		const uint32_t ib32  = eb >> 5;
		const uint32_t l0    = (eb >> 3) & 3u;
		const uint8_t *blk   = wr + static_cast<uint64_t>(kb >> 8) * 98ull;
		const uint32_t aux32 = read_u32_le(blk + 66u + 4u * ib32);
		const float    db    = read_f16_le(blk) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
		const uint8_t *qs    = blk + 2u + ib32 * 8u + l0 * 2u;
		float          v[16];
#pragma unroll
		for (uint32_t grp = 0u; grp < 2u; grp++) {
			const uint32_t signs = kIqSigns[(aux32 >> (7u * (l0 + grp))) & 127u];
			ggml_iq3_group8(kIq3xxsGrid[qs[2u * grp]], kIq3xxsGrid[qs[2u * grp + 1u]], signs, db, v + 8u * grp);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ3_S) {
		const uint32_t eb   = kb & 255u;
		const uint32_t sb   = eb >> 5;
		const uint32_t l0   = (eb >> 3) & 3u;
		const uint8_t *blk  = wr + static_cast<uint64_t>(kb >> 8) * 110ull;
		const uint32_t high = blk[66u + sb];
		const uint32_t nib  = (blk[106u + (sb >> 1)] >> (4u * (sb & 1u))) & 0x0Fu;
		const float    db   = read_f16_le(blk) * static_cast<float>(1u + 2u * nib);
		const uint8_t *qs   = blk + 2u + sb * 8u + l0 * 2u;
		const uint8_t *sg   = blk + 74u + sb * 4u + l0;
		float          v[16];
#pragma unroll
		for (uint32_t grp = 0u; grp < 2u; grp++) {
			const uint32_t l  = l0 + grp;
			const uint32_t i1 = qs[2u * grp] | ((high << (8u - 2u * l)) & 256u);
			const uint32_t i2 = qs[2u * grp + 1u] | ((high << (7u - 2u * l)) & 256u);
			ggml_iq3_group8(kIq3sGrid[i1], kIq3sGrid[i2], sg[grp], db, v + 8u * grp);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q4_1) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 20ull;
		const float    d   = read_f16_le(blk);
		const float    m   = read_f16_le(blk + 2u);
		const uint8_t *qs  = blk + 4u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = qs[e];
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = d * static_cast<float>(nib) + m;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_MXFP4) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 17ull;
		const float    d   = ggml_e8m0_to_fp32_half(blk[0]);
		const uint8_t *qs  = blk + 1u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = qs[e];
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = d * static_cast<float>(kvalues_nvfp4[nib]);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ2_XXS) {
		const uint32_t eb   = kb & 255u;
		const uint32_t ib32 = eb >> 5;
		const uint32_t l0   = (eb >> 3) & 3u;
		const uint8_t *blk  = wr + static_cast<uint64_t>(kb >> 8) * 66ull;
		const uint32_t aux0 = read_u32_le(blk + 2u + 8u * ib32);
		const uint32_t aux1 = read_u32_le(blk + 6u + 8u * ib32);
		const float    db   = read_f16_le(blk) * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
		float          v[16];
#pragma unroll
		for (uint32_t grp = 0u; grp < 2u; grp++) {
			const uint32_t l     = l0 + grp;
			const uint64_t grid  = kIq2xxsGrid[(aux0 >> (8u * l)) & 0xFFu];
			const uint32_t signs = kIqSigns[(aux1 >> (7u * l)) & 127u];
			ggml_iq2_group8(grid, signs, db, v + 8u * grp);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ2_XS) {
		const uint32_t eb     = kb & 255u;
		const uint32_t ib32   = eb >> 5;
		const uint32_t l0     = (eb >> 3) & 3u;
		const uint8_t *blk    = wr + static_cast<uint64_t>(kb >> 8) * 74ull;
		const uint32_t sc     = blk[66u + ib32];
		const uint32_t sc_nib = (l0 < 2u) ? (sc & 0x0Fu) : (sc >> 4);
		const float    db     = read_f16_le(blk) * (0.5f + static_cast<float>(sc_nib)) * 0.25f;
		float          v[16];
#pragma unroll
		for (uint32_t grp = 0u; grp < 2u; grp++) {
			const uint32_t l = l0 + grp;
			const uint32_t q = read_u16_le(blk + 2u + 8u * ib32 + 2u * l);
			ggml_iq2_group8(kIq2xsGrid[q & 511u], kIqSigns[q >> 9], db, v + 8u * grp);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ2_S) {
		const uint32_t eb     = kb & 255u;
		const uint32_t ib32   = eb >> 5;
		const uint32_t l0     = (eb >> 3) & 3u;
		const uint8_t *blk    = wr + static_cast<uint64_t>(kb >> 8) * 82ull;
		const uint32_t sc     = blk[74u + ib32];
		const uint32_t sc_nib = (l0 < 2u) ? (sc & 0x0Fu) : (sc >> 4);
		const float    db     = read_f16_le(blk) * (0.5f + static_cast<float>(sc_nib)) * 0.25f;
		const uint32_t qhb    = blk[66u + ib32];
		float          v[16];
#pragma unroll
		for (uint32_t grp = 0u; grp < 2u; grp++) {
			const uint32_t l   = l0 + grp;
			const uint32_t pos = 4u * ib32 + l;
			const uint32_t idx = static_cast<uint32_t>(blk[2u + pos]) | ((qhb << (8u - 2u * l)) & 0x300u);
			ggml_iq2_group8(kIq2sGrid[idx], blk[34u + pos], db, v + 8u * grp);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ1_S) {
		const uint32_t eb    = kb & 255u;
		const uint32_t ib    = eb >> 5;
		const uint32_t l0    = (eb >> 3) & 3u;
		const uint8_t *blk   = wr + static_cast<uint64_t>(kb >> 8) * 50ull;
		const uint32_t h     = read_u16_le(blk + 34u + 2u * ib);
		const float    dl    = read_f16_le(blk) * static_cast<float>(2u * ((h >> 12) & 7u) + 1u);
		const float    delta = ((h & 0x8000u) != 0u) ? -0.125f : 0.125f;
		float          v[16];
#pragma unroll
		for (uint32_t grp = 0u; grp < 2u; grp++) {
			const uint32_t l   = l0 + grp;
			const uint32_t idx = static_cast<uint32_t>(blk[2u + 4u * ib + l]) | (((h >> (3u * l)) & 7u) << 8);
			ggml_iq1_group8(kIq1sGrid[idx], dl, delta, v + 8u * grp);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ1_M) {
		const uint32_t eb    = kb & 255u;
		const uint32_t ib    = eb >> 5;
		const uint32_t l0    = (eb >> 3) & 3u;
		const uint8_t *blk   = wr + static_cast<uint64_t>(kb >> 8) * 56ull;
		const float    d     = ggml_iq1m_d(blk);
		const uint32_t sw    = read_u16_le(blk + 48u + 2u * (ib >> 1));
		const uint32_t shift = 6u * (ib & 1u) + ((l0 >= 2u) ? 3u : 0u);
		const float    dl    = d * static_cast<float>(2u * ((sw >> shift) & 7u) + 1u);
		const uint32_t qh_b  = blk[32u + 2u * ib + (l0 >> 1)];
		float          v[16];
#pragma unroll
		for (uint32_t grp = 0u; grp < 2u; grp++) {
			const uint32_t l      = l0 + grp;
			const uint32_t qh_nib = (qh_b >> (4u * grp)) & 0x0Fu;
			const uint32_t idx    = static_cast<uint32_t>(blk[4u * ib + l]) | ((qh_nib & 7u) << 8);
			const float    delta  = ((qh_nib & 8u) != 0u) ? -0.125f : 0.125f;
			ggml_iq1_group8(kIq1sGrid[idx], dl, delta, v + 8u * grp);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_TQ1_0) {
		constexpr uint8_t kPow3[5] = {1u, 3u, 9u, 27u, 81u};
		const uint32_t    eb       = kb & 255u;
		const uint8_t    *blk      = wr + static_cast<uint64_t>(kb >> 8) * 54ull;
		const float       d        = read_f16_le(blk + 52u);
		float             v[16];
		if (eb < 160u) {
			const uint8_t  pow3 = kPow3[eb >> 5];
			const uint8_t *qp   = blk + (eb & 31u);
#pragma unroll
			for (uint32_t e = 0u; e < 16u; e++)
				v[e] = ggml_tq1_elem(qp[e], pow3, d);
		} else if (eb < 240u) {
			const uint32_t t    = eb - 160u;
			const uint8_t  pow3 = kPow3[t >> 4];
			const uint8_t *qp   = blk + 32u;
#pragma unroll
			for (uint32_t e = 0u; e < 16u; e++)
				v[e] = ggml_tq1_elem(qp[e], pow3, d);
		} else {
			const uint8_t *qh = blk + 48u;
#pragma unroll
			for (uint32_t n = 0u; n < 4u; n++) {
				const uint8_t pow3 = kPow3[n];
#pragma unroll
				for (uint32_t j = 0u; j < 4u; j++)
					v[4u * n + j] = ggml_tq1_elem(qh[j], pow3, d);
			}
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_TQ2_0) {
		const uint32_t eb  = kb & 255u;
		const uint32_t grp = eb >> 7;
		const uint32_t l   = (eb >> 5) & 3u;
		const uint32_t m0  = eb & 31u;
		const uint8_t *blk = wr + static_cast<uint64_t>(kb >> 8) * 66ull;
		const uint8_t *qs  = blk + grp * 32u + m0;
		const float    d   = read_f16_le(blk + 64u);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const int32_t q = static_cast<int32_t>((qs[e] >> (2u * l)) & 3u) - 1;
			v[e]            = static_cast<float>(q) * d;
		}
		wmma_store_f32x16<T>(dst, v);
	}
}

#endif /* CINDER_QUANT_GGML_WMMA_TILE_HIP */
