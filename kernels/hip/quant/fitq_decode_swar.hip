/*
 * Cinder: kernels/hip/quant/fitq_decode_swar.hip
 *
 * The FITQ decode is derived from the FITQ FORMAT.md section 6.6 reference decoder, Copyright 2026 Morrowmake,
 * Apache-2.0; modified (re-expressed as HIP kernels). See THIRD_PARTY_LICENSES.md section 4.
 *
 * Normative 7-code SWAR FITQ v1.0 trellis/ring decoders & MoE expert slice
 * resolvers for AMD R9700 (gfx1201, Wave32).
 */
#ifndef CINDER_FITQ_DECODE_SWAR_HIP
#define CINDER_FITQ_DECODE_SWAR_HIP

#include "hip/core/hip_common.hip"

static constexpr uint32_t FITQ_KIND_PACKED    = 0u;
static constexpr uint32_t FITQ_KIND_PLAIN8    = 1u;
static constexpr uint32_t FITQ_KIND_INT8ROW   = 2u;
static constexpr uint32_t FITQ_KIND_PACKEDROW = 3u;

static constexpr uint32_t FITQ_CODE_T2        = 1u;
static constexpr uint32_t FITQ_CODE_T2P5      = 2u;
static constexpr uint32_t FITQ_CODE_T3        = 3u;
static constexpr uint32_t FITQ_CODE_T3P5      = 4u;
static constexpr uint32_t FITQ_CODE_T4        = 5u;
static constexpr uint32_t FITQ_CODE_T5        = 6u;
static constexpr uint32_t FITQ_CODE_T6        = 7u;

static constexpr uint32_t FITQ_FLAG_MIXED_EXP = 1u << 15;

__device__ static constexpr uint32_t kFitqHipSyavK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
__device__ static constexpr uint32_t kFitqHipK0[4]    = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ static constexpr uint32_t kFitqHipK1[4]    = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

/* 16-byte inline header at plane0 + local_exp * stride when FITQ_FLAG_MIXED_EXP is set. */
struct FitqHipExpertMeta {
	uint32_t flags;
	uint32_t unit_f32_bits;
	uint32_t payload_bytes;
	uint32_t w_words;
};
static_assert(sizeof(FitqHipExpertMeta) == 16u, "FitqHipExpertMeta must be 16 bytes");

/* -------------------------------------------------------------------------- */
/* Normative 7-code SWAR trellis decoder & sign / Hadamard helpers            */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ float fitq_centre_f32(uint32_t code)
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

__device__ __forceinline__ uint32_t fitq_code_words(uint32_t code)
{
	switch (code) {
	case FITQ_CODE_T2:   return 16u;
	case FITQ_CODE_T2P5: return 20u;
	case FITQ_CODE_T3:   return 24u;
	case FITQ_CODE_T3P5: return 28u;
	case FITQ_CODE_T4:   return 32u;
	case FITQ_CODE_T5:   return 40u;
	default:             return 48u;
	}
}

__device__ __forceinline__ uint32_t fitq_window_tile32(const uint32_t *w, uint32_t nw, uint32_t e)
{
	const uint32_t B     = nw << 5;
	const uint32_t start = (e >= 32u) ? (e - 32u) : (e + B - 32u);
	const uint32_t wi    = start >> 5;
	const uint32_t bo    = start & 31u;
	const uint32_t a     = w[wi];
	if (bo == 0u)
		return a;
	const uint32_t wn = (wi + 1u == nw) ? 0u : (wi + 1u);
	return (a << bo) | (w[wn] >> (32u - bo));
}

__device__ __forceinline__ uint32_t fitq_window_tile24(const uint32_t *w, uint32_t nw, uint32_t e)
{
	const uint32_t B     = nw << 5;
	const uint32_t start = (e >= 24u) ? (e - 24u) : (e + B - 24u);
	const uint32_t wi    = start >> 5;
	const uint32_t bo    = start & 31u;
	const uint32_t a     = w[wi];
	if (bo <= 8u)
		return (a >> (8u - bo)) & 0xFFFFFFu;
	const uint32_t wn = (wi + 1u == nw) ? 0u : (wi + 1u);
	return ((a << (bo - 8u)) | (w[wn] >> (40u - bo))) & 0xFFFFFFu;
}

__device__ __forceinline__ uint32_t fitq_fine_word(const uint32_t *wf, uint32_t t, uint32_t f_bits)
{
	if (f_bits == 2u)
		return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
	if (f_bits == 3u) {
		const uint32_t g = t >> 3;
		const uint32_t s = t & 7u;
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
	const uint32_t u = wf[t >> 1];
	return (t & 1u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t fitq_swar_syav(uint32_t x, uint32_t syav_k)
{
	const uint32_t r1 = x * syav_k;
	const uint32_t y  = r1 & 0x87878787u;
	return (y + (y << 4)) + r1;
}

__device__ __forceinline__ uint32_t fitq_swar_q2_coarse(uint32_t x, uint32_t k0_c)
{
	const uint32_t A = x * k0_c;
	return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t fitq_swar_q3_coarse(uint32_t x, uint32_t k0_c, uint32_t k1_c)
{
	const uint32_t A = x * k0_c;
	const uint32_t B = x * k1_c;
	return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

struct FitqHipT5FinePlan {
	uint32_t fi0;
	uint32_t sh0;
	uint32_t m0;
	uint32_t fi1;
	uint32_t sh1;
	uint32_t m1;
	bool     two_words;
};

__device__ __forceinline__ FitqHipT5FinePlan fitq_t5_fine_plan(uint32_t step)
{
	const uint32_t g  = step >> 3;
	const uint32_t s  = step & 7u;
	const uint32_t fb = 16u + 3u * g;
	FitqHipT5FinePlan p{fb, 0u, 0x07070707u, fb, 0u, 0u, s >= 6u};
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

__device__ __forceinline__ uint32_t fitq_decode_tile_step(const uint32_t *w, uint32_t code, uint32_t t)
{
	const uint32_t ph = t & 3u;
	if (code <= FITQ_CODE_T3) {
		const uint32_t kS = (code == FITQ_CODE_T2) ? 8u : ((code == FITQ_CODE_T2P5) ? 10u : 12u);
		const uint32_t nw = (code == FITQ_CODE_T2) ? 16u : ((code == FITQ_CODE_T2P5) ? 20u : 24u);
		const uint32_t x  = fitq_window_tile32(w, nw, (t + 1u) * kS);
		return fitq_swar_syav(x, kFitqHipSyavK[ph]);
	}
	if (code == FITQ_CODE_T3P5) {
		const uint32_t x  = fitq_window_tile24(w, 12u, (t + 1u) * 6u);
		const uint32_t cv = fitq_swar_q2_coarse(x, kFitqHipK0[ph]);
		return cv + (fitq_fine_word(w + 12u, t, 2u) << 2);
	}
	const uint32_t x  = fitq_window_tile32(w, 16u, (t + 1u) * 8u);
	const uint32_t cv = fitq_swar_q3_coarse(x, kFitqHipK0[ph], kFitqHipK1[ph]);
	if (code == FITQ_CODE_T4)
		return cv + (fitq_fine_word(w + 16u, t, 2u) << 2);
	if (code == FITQ_CODE_T5)
		return (cv << 2) + 7u * fitq_fine_word(w + 16u, t, 3u);
	/* FITQ_CODE_T6 */
	return (cv << 2) + 3u * fitq_fine_word(w + 16u, t, 4u);
}

/* General circular bit-window extractor for packedrow short tail rings (32*m values). */
__device__ __forceinline__ uint32_t fitq_ring_bit(const uint32_t *w, int32_t B, int32_t x)
{
	int32_t m = x % B;
	if (m < 0)
		m += B;
	const uint32_t ux = static_cast<uint32_t>(m);
	return (w[ux >> 5] >> (31u - (ux & 31u))) & 1u;
}

__device__ __forceinline__ uint32_t fitq_ring_window(const uint32_t *w, int32_t B, int32_t e, uint32_t L)
{
	uint32_t s = 0u;
	for (uint32_t i = 0u; i < L; i++)
		s = (s << 1) | fitq_ring_bit(w, B, e - static_cast<int32_t>(L) + static_cast<int32_t>(i));
	return s;
}

__device__ __forceinline__ uint32_t fitq_decode_ring_step(const uint32_t *w,
							  uint32_t        code,
							  uint32_t        nvals,
							  uint32_t        t)
{
	const uint32_t n_steps = nvals >> 2;
	const uint32_t ph      = t & 3u;
	if (code <= FITQ_CODE_T3) {
		const uint32_t kS = (code == FITQ_CODE_T2) ? 8u : ((code == FITQ_CODE_T2P5) ? 10u : 12u);
		const int32_t  B  = static_cast<int32_t>(n_steps * kS);
		const uint32_t x  = fitq_ring_window(w, B, static_cast<int32_t>((t + 1u) * kS), 32u);
		return fitq_swar_syav(x, kFitqHipSyavK[ph]);
	}
	const uint32_t kS_c = (code == FITQ_CODE_T3P5) ? 6u : 8u;
	const uint32_t L    = (code == FITQ_CODE_T3P5) ? 24u : 32u;
	const int32_t  B_c  = static_cast<int32_t>(n_steps * kS_c);
	const uint32_t W_c  = (static_cast<uint32_t>(B_c) + 31u) >> 5;
	const uint32_t x    = fitq_ring_window(w, B_c, static_cast<int32_t>((t + 1u) * kS_c), L);
	if (code == FITQ_CODE_T3P5) {
		const uint32_t cv = fitq_swar_q2_coarse(x, kFitqHipK0[ph]);
		return cv + (fitq_fine_word(w + W_c, t, 2u) << 2);
	}
	const uint32_t cv = fitq_swar_q3_coarse(x, kFitqHipK0[ph], kFitqHipK1[ph]);
	if (code == FITQ_CODE_T4)
		return cv + (fitq_fine_word(w + W_c, t, 2u) << 2);
	if (code == FITQ_CODE_T5)
		return (cv << 2) + 7u * fitq_fine_word(w + W_c, t, 3u);
	return (cv << 2) + 3u * fitq_fine_word(w + W_c, t, 4u);
}


struct FitqHipExpertSlice {
	const uint8_t *w;
	uint32_t       kind;
	uint32_t       code;
	uint32_t       rot_out;
	uint32_t       row_bytes;
	uint32_t       w_words;
	float          unit_f32;
};

__device__ __forceinline__ FitqHipExpertSlice fitq_resolve_expert(
	const uint8_t *W_base,
	uint64_t       w_stride,
	uint32_t       local_exp,
	uint32_t       base_flags,
	uint32_t       base_rb,
	uint32_t       base_w_words,
	float          base_unit,
	uint32_t       K)
{
	const uint8_t *ebase = W_base + static_cast<uint64_t>(local_exp) * w_stride;
	if ((base_flags & FITQ_FLAG_MIXED_EXP) != 0u) {
		const FitqHipExpertMeta *em   = reinterpret_cast<const FitqHipExpertMeta *>(ebase);
		const uint32_t           ef   = em->flags;
		const uint32_t           kind = ef & 0x7u;
		const uint32_t           ww   = em->w_words;
		return FitqHipExpertSlice{
			ebase + 16ull,
			kind,
			(ef >> 3) & 0x7u,
			1u << ((ef >> 10) & 0x7u),
			(kind == FITQ_KIND_PACKED) ? ((K >> 4) * ww * 4u) : K,
			ww,
			__uint_as_float(em->unit_f32_bits),
		};
	}
	return FitqHipExpertSlice{
		ebase,
		base_flags & 0x7u,
		(base_flags >> 3) & 0x7u,
		1u << ((base_flags >> 10) & 0x7u),
		base_rb,
		base_w_words,
		base_unit,
	};
}

__device__ __forceinline__ uint32_t fitq_expert_rot_out(const uint8_t *W_base,
							uint64_t       w_stride,
							uint32_t       local_exp,
							uint32_t       base_flags)
{
	if ((base_flags & FITQ_FLAG_MIXED_EXP) != 0u) {
		const FitqHipExpertMeta *em = reinterpret_cast<const FitqHipExpertMeta *>(
			W_base + static_cast<uint64_t>(local_exp) * w_stride);
		return 1u << ((em->flags >> 10) & 0x7u);
	}
	return 1u << ((base_flags >> 10) & 0x7u);
}


#endif /* CINDER_FITQ_DECODE_SWAR_HIP */
