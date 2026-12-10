/*
 * Cinder: engine/kernels/quant_fitq.hip
 *
 * Native zero-copy 2-4 plane FITQ v1.0 (WeightFormat::Fitq) HIP 7 kernels for
 * AMD R9700 (gfx1201, RDNA 4, Wave32):
 *   - Normative 7-code SWAR decoder (t2, t2p5, t3 SyAv; t3p5, t4, t5, t6
 *     split-trellis Q2/Q3) + plain8 + int8row + packedrow (bit-exact to quant_fitq.cpp).
 *   - Standalone power-of-2 Sylvester Hadamard input rotation (rot_in 1..4096 via LDS)
 *     and in-place output rotation epilogue (rot_out 1..128).
 *   - Wave32 coalesced decode GEMV, 64x64 FP16 WMMA prefill (hip_wmma.hip),
 *     embeddings (int8row / packedrow with single-token fast path), and uniform +
 *     mixed-expert MoE (fitq_rotate_in_moe, moe_gate_up_swiglu_fitq,
 *     moe_down_weighted_reduce_fitq).
 *
 * Hardware invariants:
 *   - Zero raw __shfl_down/__shfl_xor (uses hip_common.hip wave32_sum).
 *   - Zero system-scope PCIe atomics.
 */
#ifndef CINDER_QUANT_FITQ_HIP
#define CINDER_QUANT_FITQ_HIP

#include "hip_common.hip"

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

/* Decode 4 uint8 weights for step t in [0, 64) of one 16x16 FITQ tile (bit-exact to quant_fitq.cpp). */
__device__ __forceinline__ uint32_t fitq_decode_tile_step(const uint32_t *w, uint32_t code, uint32_t t)
{
	const uint32_t ph = t & 3u;
	if (code <= FITQ_CODE_T3) {
		const uint32_t kS = (code == FITQ_CODE_T2) ? 8u : ((code == FITQ_CODE_T2P5) ? 10u : 12u);
		const uint32_t nw = (code == FITQ_CODE_T2) ? 16u : ((code == FITQ_CODE_T2P5) ? 20u : 24u);
		const uint32_t x  = fitq_window_tile32(w, nw, (t + 1u) * kS);
		const uint32_t r1 = x * kFitqHipSyavK[ph];
		const uint32_t y  = r1 & 0x87878787u;
		return (y + (y << 4)) + r1;
	}
	if (code == FITQ_CODE_T3P5) {
		const uint32_t x  = fitq_window_tile24(w, 12u, (t + 1u) * 6u);
		const uint32_t A  = x * kFitqHipK0[ph];
		const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
		const uint32_t fv = fitq_fine_word(w + 12u, t, 2u);
		return cv + (fv << 2);
	}
	const uint32_t x  = fitq_window_tile32(w, 16u, (t + 1u) * 8u);
	const uint32_t A  = x * kFitqHipK0[ph];
	const uint32_t B  = x * kFitqHipK1[ph];
	const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
	if (code == FITQ_CODE_T4) {
		const uint32_t fv = fitq_fine_word(w + 16u, t, 2u);
		return cv + (fv << 2);
	}
	if (code == FITQ_CODE_T5) {
		const uint32_t fv = fitq_fine_word(w + 16u, t, 3u);
		return (cv << 2) + 7u * fv;
	}
	/* FITQ_CODE_T6 */
	const uint32_t fv = fitq_fine_word(w + 16u, t, 4u);
	return (cv << 2) + 3u * fv;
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
		const uint32_t r1 = x * kFitqHipSyavK[ph];
		const uint32_t y  = r1 & 0x87878787u;
		return (y + (y << 4)) + r1;
	}
	const uint32_t kS_c = (code == FITQ_CODE_T3P5) ? 6u : 8u;
	const uint32_t L    = (code == FITQ_CODE_T3P5) ? 24u : 32u;
	const int32_t  B_c  = static_cast<int32_t>(n_steps * kS_c);
	const uint32_t W_c  = (static_cast<uint32_t>(B_c) + 31u) >> 5;
	const uint32_t x    = fitq_ring_window(w, B_c, static_cast<int32_t>((t + 1u) * kS_c), L);
	const uint32_t A    = x * kFitqHipK0[ph];
	if (code == FITQ_CODE_T3P5) {
		const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
		const uint32_t fv = fitq_fine_word(w + W_c, t, 2u);
		return cv + (fv << 2);
	}
	const uint32_t B  = x * kFitqHipK1[ph];
	const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
	if (code == FITQ_CODE_T4)
		return cv + (fitq_fine_word(w + W_c, t, 2u) << 2);
	if (code == FITQ_CODE_T5)
		return (cv << 2) + 7u * fitq_fine_word(w + W_c, t, 3u);
	return (cv << 2) + 3u * fitq_fine_word(w + W_c, t, 4u);
}

__device__ __forceinline__ float fitq_sign_bit(const uint32_t *bits, uint32_t idx)
{
	return ((bits[idx >> 5] >> (idx & 31u)) & 1u) ? -1.0f : 1.0f;
}

/*
 * In-register orthonormal Sylvester FWHT over 128 elements split across one wave32
 * (lane holds elements 4*lane + {0..3}), for any power-of-2 block size blk in {2, 4, 8, 16, 32, 64, 128}.
 * When blk < 128, transforms 128/blk independent sub-blocks simultaneously. Zero barriers, zero LDS.
 */
__device__ __forceinline__ void fitq_wave32_fwht_4(float (&v)[4], uint32_t blk, uint32_t lane)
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
	for (int mask = 1; mask <= 16; mask <<= 1) {
		if (blk > static_cast<uint32_t>(mask << 2)) {
			const bool hi = (lane & static_cast<uint32_t>(mask)) != 0u;
#pragma unroll
			for (int i = 0; i < 4; i++) {
				const float peer = wave32_shfl_xor(v[i], mask);
				v[i] = hi ? (peer - v[i]) : (v[i] + peer);
			}
		}
	}
	const float inv = rsqrtf(static_cast<float>(blk));
#pragma unroll
	for (int i = 0; i < 4; i++)
		v[i] *= inv;
}

/* Unscaled 128-point in-register Sylvester FWHT (stages 0..6) for blk >= 256 pre-pass. */
__device__ __forceinline__ void fitq_wave32_fwht_128_unscaled(float (&v)[4], uint32_t lane)
{
	const float a0 = v[0] + v[1], b0 = v[0] - v[1];
	const float a1 = v[2] + v[3], b1 = v[2] - v[3];
	v[0] = a0 + a1;
	v[2] = a0 - a1;
	v[1] = b0 + b1;
	v[3] = b0 - b1;
#pragma unroll
	for (int mask = 1; mask <= 16; mask <<= 1) {
		const bool hi = (lane & static_cast<uint32_t>(mask)) != 0u;
#pragma unroll
		for (int i = 0; i < 4; i++) {
			const float peer = wave32_shfl_xor(v[i], mask);
			v[i] = hi ? (peer - v[i]) : (v[i] + peer);
		}
	}
}

/*
 * Large Sylvester FWHT (blk power of 2 in 256..4096) with sign_in load, in-register 128-point
 * stages 0..6, upper stages 7..(log2(blk)-2) in dynamic sh[0..blk-1], and final stage fused
 * with 1/sqrt(blk) scaling writing straight to orow[b0..b0+blk-1].
 */
__device__ __forceinline__ void fitq_lds_fwht_large_store(
	float          *sh,
	const float    *xrow,
	const uint32_t *sign_in,
	float          *orow,
	uint32_t        b0,
	uint32_t        blk,
	uint32_t        has_sign_in,
	uint32_t        tid,
	uint32_t        tg_size)
{
	const uint32_t n_waves  = tg_size >> 5;
	const uint32_t sg       = tid >> 5;
	const uint32_t lane     = tid & 31u;
	const uint32_t n_chunks = blk >> 7;
	for (uint32_t c = sg; c < n_chunks; c += n_waves) {
		const uint32_t base = (c << 7) + (lane << 2);
		float          v[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t k = b0 + base + i;
			float          x = xrow[k];
			if (has_sign_in != 0u)
				x *= fitq_sign_bit(sign_in, k);
			v[i] = x;
		}
		fitq_wave32_fwht_128_unscaled(v, lane);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++)
			sh[base + i] = v[i];
	}

	const uint32_t half_blk = blk >> 1;
	uint32_t       stage    = 7u;
	for (uint32_t h = 128u; h < half_blk; h <<= 1, stage++) {
		__syncthreads();
		const uint32_t mask = h - 1u;
		for (uint32_t p = tid; p < half_blk; p += tg_size) {
			const uint32_t grp = p >> stage;
			const uint32_t j   = p & mask;
			const uint32_t i0  = (grp << (stage + 1u)) | j;
			const uint32_t i1  = i0 | h;
			const float    a   = sh[i0];
			const float    b   = sh[i1];
			sh[i0] = a + b;
			sh[i1] = a - b;
		}
	}
	__syncthreads();
	const float inv = rsqrtf(static_cast<float>(blk));
	for (uint32_t i = tid; i < half_blk; i += tg_size) {
		const float a = sh[i];
		const float b = sh[i + half_blk];
		orow[b0 + i]            = (a + b) * inv;
		orow[b0 + i + half_blk] = (a - b) * inv;
	}
}

/* -------------------------------------------------------------------------- */
/* 1. Standalone input rotation pre-pass (rot_in in 2..4096)                  */
/*    - rot_in <= 128: Grid (ceil(K/128), n_tokens, 1), Block (32, 1, 1)      */
/*    - rot_in >= 256: Grid (K/rot_in, n_tokens, 1), Block min(256,rot/4)     */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void fitq_rotate_in(
	const float    *X,
	const uint32_t *sign_in,
	float          *X_rot,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        rot_in,
	uint32_t        has_sign_in)
{
	const uint32_t tok = blockIdx.y;
	if (tok >= n_tokens)
		return;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const float   *xrow    = X + static_cast<uint64_t>(tok) * K;
	float         *orow    = X_rot + static_cast<uint64_t>(tok) * K;

	if (rot_in <= 128u) {
		const uint32_t b0 = blockIdx.x * 128u;
		if (b0 >= K)
			return;
		const uint32_t lane = tid & 31u;
		float          v[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t k = b0 + (lane << 2) + i;
			float          x = (k < K) ? xrow[k] : 0.0f;
			if (k < K && has_sign_in != 0u)
				x *= fitq_sign_bit(sign_in, k);
			v[i] = x;
		}
		fitq_wave32_fwht_4(v, rot_in, lane);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t k = b0 + (lane << 2) + i;
			if (k < K)
				orow[k] = v[i];
		}
		return;
	}

	const uint32_t b0 = blockIdx.x * rot_in;
	if (b0 >= K)
		return;
	extern __shared__ float sh[];
	fitq_lds_fwht_large_store(sh, xrow, sign_in, orow, b0, rot_in, has_sign_in, tid, tg_size);
}

/* -------------------------------------------------------------------------- */
/* 2. In-place output inverse rotation epilogue (rot_out in 2..128)           */
/*    Grid: (ceil(R / 128), n_tokens, 1), Block: (32, 1, 1) (0 barriers)      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(32) void fitq_rotate_out(
	float          *Y,
	const uint32_t *out_signs,
	const float    *bias,
	uint32_t        n_tokens,
	uint32_t        R,
	uint32_t        rot_out,
	uint32_t        has_bias,
	uint32_t        out_signs_phase)
{
	const uint32_t tok = blockIdx.y;
	const uint32_t b0  = blockIdx.x * 128u;
	if (tok >= n_tokens || b0 >= R)
		return;

	const uint32_t lane = threadIdx.x & 31u;
	float         *yrow = Y + static_cast<uint64_t>(tok) * R;
	float          v[4];
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t r = b0 + (lane << 2) + i;
		v[i] = (r < R) ? yrow[r] : 0.0f;
	}
	fitq_wave32_fwht_4(v, rot_out, lane);
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t r = b0 + (lane << 2) + i;
		if (r < R) {
			float val = v[i] * fitq_sign_bit(out_signs, r + out_signs_phase);
			if (has_bias != 0u)
				val += bias[r];
			yrow[r] = val;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 3. Unrotated embedding lookups: int8row (256 threads) & packedrow (64 th.) */
/*    Grid: (ceil(d_model / 256), n_tokens, 1)                                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void embed_lookup_fitq_int8row(
	const int32_t  *token_ids,
	const uint8_t  *W,
	const uint16_t *scales,
	float          *out,
	uint32_t        n_tokens,
	uint32_t        d_model,
	uint32_t        vocab_size,
	uint32_t        w_row_bytes,
	int32_t         single_tok_id)
{
	const uint32_t tok = blockIdx.y;
	const uint32_t col = blockIdx.x * 256u + threadIdx.x;
	if (tok >= n_tokens || col >= d_model)
		return;

	const int32_t id  = (single_tok_id >= 0) ? single_tok_id : token_ids[tok];
	float        *dst = out + static_cast<uint64_t>(tok) * d_model + col;
	if (id < 0 || static_cast<uint32_t>(id) >= vocab_size) {
		*dst = 0.0f;
		return;
	}
	const uint32_t r  = static_cast<uint32_t>(id);
	const float    sc = f16_bits_to_f32(scales[r]);
	const uint8_t  u  = W[static_cast<uint64_t>(r) * w_row_bytes + col];
	*dst              = sc * static_cast<float>(static_cast<int32_t>(u) - 128);
}

extern "C" __global__ __launch_bounds__(64) void embed_lookup_fitq_packedrow(
	const int32_t  *token_ids,
	const uint32_t *W,
	const uint16_t *scales,
	float          *out,
	uint32_t        n_tokens,
	uint32_t        d_model,
	uint32_t        vocab_size,
	uint32_t        row_words,
	uint32_t        code,
	float           unit_f32,
	int32_t         single_tok_id)
{
	/* Each thread decodes 4 consecutive values (one step) of the row piece covering its cols. */
	const uint32_t tok = blockIdx.y;
	const uint32_t grp = blockIdx.x * 64u + threadIdx.x;
	const uint32_t col = grp * 4u;
	if (tok >= n_tokens || col >= d_model)
		return;

	const int32_t id  = (single_tok_id >= 0) ? single_tok_id : token_ids[tok];
	float        *dst = out + static_cast<uint64_t>(tok) * d_model + col;
	if (id < 0 || static_cast<uint32_t>(id) >= vocab_size) {
		dst[0] = 0.0f;
		dst[1] = 0.0f;
		dst[2] = 0.0f;
		dst[3] = 0.0f;
		return;
	}
	const uint32_t  r           = static_cast<uint32_t>(id);
	const float     sc          = f16_bits_to_f32(scales[r]);
	const float     centre      = fitq_centre_f32(code);
	const uint32_t  w_full      = fitq_code_words(code);
	const uint32_t  piece_idx   = col >> 8;
	const uint32_t  in_piece    = col & 255u;
	const uint32_t  piece_start = piece_idx << 8;
	const uint32_t  piece_vals  = min(256u, d_model - piece_start);
	const uint32_t *wp          = W + static_cast<uint64_t>(r) * row_words +
				      static_cast<uint64_t>(piece_idx) * w_full;
	const uint32_t  step        = in_piece >> 2;
	const uint32_t  qw          = (piece_vals == 256u)
					      ? fitq_decode_tile_step(wp, code, step)
					      : fitq_decode_ring_step(wp, code, piece_vals, step);
	dst[0] = ((static_cast<float>(qw & 0xFFu) - centre) * unit_f32) * sc;
	dst[1] = ((static_cast<float>((qw >> 8) & 0xFFu) - centre) * unit_f32) * sc;
	dst[2] = ((static_cast<float>((qw >> 16) & 0xFFu) - centre) * unit_f32) * sc;
	dst[3] = ((static_cast<float>((qw >> 24) & 0xFFu) - centre) * unit_f32) * sc;
}

/* -------------------------------------------------------------------------- */
/* 4. High-occupancy coalesced Wave32 Decode / Scalar GEMV                    */
/*    - FITQ_KIND_PACKED (and MoE Packed/Plain8): 32 or 128 threads (1 or 4   */
/*      wave32s) per 16 output rows (full 16x16 tile strip, 2 rows/lane,      */
/*      2x K-tile load-pipelined unroll; zero LDS/barriers for 1-wave,        */
/*      single 256-byte LDS reduction at epilogue for 4-wave K-split)         */
/*      Grid: (R / 16, n_tokens, 1), Block: (32 or 128, 1, 1)                 */
/*    - Plain8 / Int8Row / PackedRow (dense): 128 threads (4 wave32) / 4 rows */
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
			const uint32_t *tp1 = tp + step1_w;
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
			const uint32_t r0_0 = x0_0 * syav_k;
			const uint32_t y0_0 = r0_0 & 0x87878787u;
			acc0 = fitq_fma_u8x4(xv0, (y0_0 + (y0_0 << 4)) + r0_0, centre, acc0);

			const uint32_t x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
			const uint32_t r1_0 = x1_0 * syav_k;
			const uint32_t y1_0 = r1_0 & 0x87878787u;
			acc1 = fitq_fma_u8x4(xv0, (y1_0 + (y1_0 << 4)) + r1_0, centre, acc1);

			const uint32_t x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
			const uint32_t r0_1 = x0_1 * syav_k;
			const uint32_t y0_1 = r0_1 & 0x87878787u;
			acc0 = fitq_fma_u8x4(xv1, (y0_1 + (y0_1 << 4)) + r0_1, centre, acc0);

			const uint32_t x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
			const uint32_t r1_1 = x1_1 * syav_k;
			const uint32_t y1_1 = r1_1 & 0x87878787u;
			acc1 = fitq_fma_u8x4(xv1, (y1_1 + (y1_1 << 4)) + r1_1, centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint32_t a0 = tp[wi0];
			const uint32_t a1 = tp[wi1];
			const uint32_t x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
			const uint32_t x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
			const float4   xv = x4[(jt << 2) | cg];
			const uint32_t r0 = x0 * syav_k;
			const uint32_t y0 = r0 & 0x87878787u;
			acc0 = fitq_fma_u8x4(xv, (y0 + (y0 << 4)) + r0, centre, acc0);
			const uint32_t r1 = x1 * syav_k;
			const uint32_t y1 = r1 & 0x87878787u;
			acc1 = fitq_fma_u8x4(xv, (y1 + (y1 << 4)) + r1, centre, acc1);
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
			const uint32_t A0_0 = x0_0 * k0_c;
			const uint32_t c0_0 = (A0_0 & 0x0F0F0F0Fu) + ((A0_0 >> 4) & 0x0F0F0F0Fu);
			acc0 = fitq_fma_u8x4(xv0, c0_0 + (((f0_0 >> fsh) & 0x03030303u) << 2), centre, acc0);

			const uint32_t x1_0 = (bo <= 8u) ? ((a1_0 >> (8u - bo)) & 0xFFFFFFu)
							 : (((a1_0 << (bo - 8u)) | (b1_0 >> (40u - bo))) & 0xFFFFFFu);
			const uint32_t A1_0 = x1_0 * k0_c;
			const uint32_t c1_0 = (A1_0 & 0x0F0F0F0Fu) + ((A1_0 >> 4) & 0x0F0F0F0Fu);
			acc1 = fitq_fma_u8x4(xv0, c1_0 + (((f1_0 >> fsh) & 0x03030303u) << 2), centre, acc1);

			const uint32_t x0_1 = (bo <= 8u) ? ((a0_1 >> (8u - bo)) & 0xFFFFFFu)
							 : (((a0_1 << (bo - 8u)) | (b0_1 >> (40u - bo))) & 0xFFFFFFu);
			const uint32_t A0_1 = x0_1 * k0_c;
			const uint32_t c0_1 = (A0_1 & 0x0F0F0F0Fu) + ((A0_1 >> 4) & 0x0F0F0F0Fu);
			acc0 = fitq_fma_u8x4(xv1, c0_1 + (((f0_1 >> fsh) & 0x03030303u) << 2), centre, acc0);

			const uint32_t x1_1 = (bo <= 8u) ? ((a1_1 >> (8u - bo)) & 0xFFFFFFu)
							 : (((a1_1 << (bo - 8u)) | (b1_1 >> (40u - bo))) & 0xFFFFFFu);
			const uint32_t A1_1 = x1_1 * k0_c;
			const uint32_t c1_1 = (A1_1 & 0x0F0F0F0Fu) + ((A1_1 >> 4) & 0x0F0F0F0Fu);
			acc1 = fitq_fma_u8x4(xv1, c1_1 + (((f1_1 >> fsh) & 0x03030303u) << 2), centre, acc1);
		}
		if (jt < n_ktiles) {
			const uint32_t a0 = tp[wi0];
			const uint32_t a1 = tp[wi1];
			const uint32_t x0 = (bo <= 8u) ? ((a0 >> (8u - bo)) & 0xFFFFFFu)
						       : (((a0 << (bo - 8u)) | (tp[wn0] >> (40u - bo))) & 0xFFFFFFu);
			const uint32_t x1 = (bo <= 8u) ? ((a1 >> (8u - bo)) & 0xFFFFFFu)
						       : (((a1 << (bo - 8u)) | (tp[wn1] >> (40u - bo))) & 0xFFFFFFu);
			const float4   xv = x4[(jt << 2) | cg];
			const uint32_t A0 = x0 * k0_c;
			const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu);
			acc0 = fitq_fma_u8x4(xv, c0 + (((tp[fi0] >> fsh) & 0x03030303u) << 2), centre, acc0);
			const uint32_t A1 = x1 * k0_c;
			const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu);
			acc1 = fitq_fma_u8x4(xv, c1 + (((tp[fi1] >> fsh) & 0x03030303u) << 2), centre, acc1);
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
				const uint32_t A0_0 = x0_0 * k0_c, B0_0 = x0_0 * k1_c;
				const uint32_t c0_0 = (A0_0 & 0x0F0F0F0Fu) + ((A0_0 >> 4) & 0x0F0F0F0Fu) + (B0_0 & 0x0F0F0F0Fu);
				acc0 = fitq_fma_u8x4(xv0, c0_0 + (((f0_0 >> fsh) & 0x03030303u) << 2), centre, acc0);

				const uint32_t x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
				const uint32_t A1_0 = x1_0 * k0_c, B1_0 = x1_0 * k1_c;
				const uint32_t c1_0 = (A1_0 & 0x0F0F0F0Fu) + ((A1_0 >> 4) & 0x0F0F0F0Fu) + (B1_0 & 0x0F0F0F0Fu);
				acc1 = fitq_fma_u8x4(xv0, c1_0 + (((f1_0 >> fsh) & 0x03030303u) << 2), centre, acc1);

				const uint32_t x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
				const uint32_t A0_1 = x0_1 * k0_c, B0_1 = x0_1 * k1_c;
				const uint32_t c0_1 = (A0_1 & 0x0F0F0F0Fu) + ((A0_1 >> 4) & 0x0F0F0F0Fu) + (B0_1 & 0x0F0F0F0Fu);
				acc0 = fitq_fma_u8x4(xv1, c0_1 + (((f0_1 >> fsh) & 0x03030303u) << 2), centre, acc0);

				const uint32_t x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
				const uint32_t A1_1 = x1_1 * k0_c, B1_1 = x1_1 * k1_c;
				const uint32_t c1_1 = (A1_1 & 0x0F0F0F0Fu) + ((A1_1 >> 4) & 0x0F0F0F0Fu) + (B1_1 & 0x0F0F0F0Fu);
				acc1 = fitq_fma_u8x4(xv1, c1_1 + (((f1_1 >> fsh) & 0x03030303u) << 2), centre, acc1);
			}
			if (jt < n_ktiles) {
				const uint32_t a0 = tp[wi0];
				const uint32_t a1 = tp[wi1];
				const uint32_t x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
				const uint32_t x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
				const float4   xv = x4[(jt << 2) | cg];
				const uint32_t A0 = x0 * k0_c, B0 = x0 * k1_c;
				const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
				acc0 = fitq_fma_u8x4(xv, c0 + (((tp[fi0] >> fsh) & 0x03030303u) << 2), centre, acc0);
				const uint32_t A1 = x1 * k0_c, B1 = x1 * k1_c;
				const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);
				acc1 = fitq_fma_u8x4(xv, c1 + (((tp[fi1] >> fsh) & 0x03030303u) << 2), centre, acc1);
			}
			return make_float2(acc0, acc1);
		} else if constexpr (CODE == FITQ_CODE_T5) {
			const uint32_t g  = step0 >> 3;
			const uint32_t s  = step0 & 7u;
			const uint32_t fb = 16u + 3u * g;
			uint32_t fi0 = fb, sh0 = 0u, m0 = 0x07070707u;
			uint32_t fi1 = fb, sh1 = 0u, m1 = 0u;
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
			const bool     two_words = (s >= 6u);
			const uint32_t fi0_r1    = fi0 + 12u;
			const uint32_t fi1_r1    = fi1 + 12u;
			for (; jt + n_sg < n_ktiles; jt += jt_step, tp += step2_w) {
				const uint32_t *tp1  = tp + step1_w;
				const uint32_t  a0_0 = tp[wi0];
				const uint32_t  a1_0 = tp[wi1];
				const uint32_t  b0_0 = (bo == 0u) ? 0u : tp[wn0];
				const uint32_t  b1_0 = (bo == 0u) ? 0u : tp[wn1];
				const uint32_t  f0a  = tp[fi0];
				const uint32_t  f0b  = two_words ? tp[fi1] : 0u;
				const uint32_t  f1a  = tp[fi0_r1];
				const uint32_t  f1b  = two_words ? tp[fi1_r1] : 0u;
				const float4    xv0  = x4[(jt << 2) | cg];
				const uint32_t  a0_1 = tp1[wi0];
				const uint32_t  a1_1 = tp1[wi1];
				const uint32_t  b0_1 = (bo == 0u) ? 0u : tp1[wn0];
				const uint32_t  b1_1 = (bo == 0u) ? 0u : tp1[wn1];
				const uint32_t  g0a  = tp1[fi0];
				const uint32_t  g0b  = two_words ? tp1[fi1] : 0u;
				const uint32_t  g1a  = tp1[fi0_r1];
				const uint32_t  g1b  = two_words ? tp1[fi1_r1] : 0u;
				const float4    xv1  = x4[((jt + n_sg) << 2) | cg];

				const uint32_t x0_0 = (bo == 0u) ? a0_0 : ((a0_0 << bo) | (b0_0 >> rsh));
				const uint32_t A0_0 = x0_0 * k0_c, B0_0 = x0_0 * k1_c;
				const uint32_t c0_0 = (A0_0 & 0x0F0F0F0Fu) + ((A0_0 >> 4) & 0x0F0F0F0Fu) + (B0_0 & 0x0F0F0F0Fu);
				const uint32_t fv0_0 = ((f0a >> sh0) & m0) | (two_words ? ((f0b >> sh1) & m1) : 0u);
				acc0 = fitq_fma_u8x4(xv0, (c0_0 << 2) + 7u * fv0_0, centre, acc0);

				const uint32_t x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
				const uint32_t A1_0 = x1_0 * k0_c, B1_0 = x1_0 * k1_c;
				const uint32_t c1_0 = (A1_0 & 0x0F0F0F0Fu) + ((A1_0 >> 4) & 0x0F0F0F0Fu) + (B1_0 & 0x0F0F0F0Fu);
				const uint32_t fv1_0 = ((f1a >> sh0) & m0) | (two_words ? ((f1b >> sh1) & m1) : 0u);
				acc1 = fitq_fma_u8x4(xv0, (c1_0 << 2) + 7u * fv1_0, centre, acc1);

				const uint32_t x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
				const uint32_t A0_1 = x0_1 * k0_c, B0_1 = x0_1 * k1_c;
				const uint32_t c0_1 = (A0_1 & 0x0F0F0F0Fu) + ((A0_1 >> 4) & 0x0F0F0F0Fu) + (B0_1 & 0x0F0F0F0Fu);
				const uint32_t fv0_1 = ((g0a >> sh0) & m0) | (two_words ? ((g0b >> sh1) & m1) : 0u);
				acc0 = fitq_fma_u8x4(xv1, (c0_1 << 2) + 7u * fv0_1, centre, acc0);

				const uint32_t x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
				const uint32_t A1_1 = x1_1 * k0_c, B1_1 = x1_1 * k1_c;
				const uint32_t c1_1 = (A1_1 & 0x0F0F0F0Fu) + ((A1_1 >> 4) & 0x0F0F0F0Fu) + (B1_1 & 0x0F0F0F0Fu);
				const uint32_t fv1_1 = ((g1a >> sh0) & m0) | (two_words ? ((g1b >> sh1) & m1) : 0u);
				acc1 = fitq_fma_u8x4(xv1, (c1_1 << 2) + 7u * fv1_1, centre, acc1);
			}
			if (jt < n_ktiles) {
				const uint32_t a0  = tp[wi0];
				const uint32_t a1  = tp[wi1];
				const uint32_t x0  = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
				const uint32_t x1  = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
				const float4   xv  = x4[(jt << 2) | cg];
				const uint32_t A0  = x0 * k0_c, B0 = x0 * k1_c;
				const uint32_t c0  = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
				uint32_t       fv0 = (tp[fi0] >> sh0) & m0;
				if (two_words) fv0 |= (tp[fi1] >> sh1) & m1;
				acc0 = fitq_fma_u8x4(xv, (c0 << 2) + 7u * fv0, centre, acc0);
				const uint32_t A1  = x1 * k0_c, B1 = x1 * k1_c;
				const uint32_t c1  = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);
				uint32_t       fv1 = (tp[fi0_r1] >> sh0) & m0;
				if (two_words) fv1 |= (tp[fi1_r1] >> sh1) & m1;
				acc1 = fitq_fma_u8x4(xv, (c1 << 2) + 7u * fv1, centre, acc1);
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
				const uint32_t A0_0 = x0_0 * k0_c, B0_0 = x0_0 * k1_c;
				const uint32_t c0_0 = (A0_0 & 0x0F0F0F0Fu) + ((A0_0 >> 4) & 0x0F0F0F0Fu) + (B0_0 & 0x0F0F0F0Fu);
				acc0 = fitq_fma_u8x4(xv0, (c0_0 << 2) + 3u * ((f0_0 >> fsh) & 0x0F0F0F0Fu), centre, acc0);

				const uint32_t x1_0 = (bo == 0u) ? a1_0 : ((a1_0 << bo) | (b1_0 >> rsh));
				const uint32_t A1_0 = x1_0 * k0_c, B1_0 = x1_0 * k1_c;
				const uint32_t c1_0 = (A1_0 & 0x0F0F0F0Fu) + ((A1_0 >> 4) & 0x0F0F0F0Fu) + (B1_0 & 0x0F0F0F0Fu);
				acc1 = fitq_fma_u8x4(xv0, (c1_0 << 2) + 3u * ((f1_0 >> fsh) & 0x0F0F0F0Fu), centre, acc1);

				const uint32_t x0_1 = (bo == 0u) ? a0_1 : ((a0_1 << bo) | (b0_1 >> rsh));
				const uint32_t A0_1 = x0_1 * k0_c, B0_1 = x0_1 * k1_c;
				const uint32_t c0_1 = (A0_1 & 0x0F0F0F0Fu) + ((A0_1 >> 4) & 0x0F0F0F0Fu) + (B0_1 & 0x0F0F0F0Fu);
				acc0 = fitq_fma_u8x4(xv1, (c0_1 << 2) + 3u * ((f0_1 >> fsh) & 0x0F0F0F0Fu), centre, acc0);

				const uint32_t x1_1 = (bo == 0u) ? a1_1 : ((a1_1 << bo) | (b1_1 >> rsh));
				const uint32_t A1_1 = x1_1 * k0_c, B1_1 = x1_1 * k1_c;
				const uint32_t c1_1 = (A1_1 & 0x0F0F0F0Fu) + ((A1_1 >> 4) & 0x0F0F0F0Fu) + (B1_1 & 0x0F0F0F0Fu);
				acc1 = fitq_fma_u8x4(xv1, (c1_1 << 2) + 3u * ((f1_1 >> fsh) & 0x0F0F0F0Fu), centre, acc1);
			}
			if (jt < n_ktiles) {
				const uint32_t a0 = tp[wi0];
				const uint32_t a1 = tp[wi1];
				const uint32_t x0 = (bo == 0u) ? a0 : ((a0 << bo) | (tp[wn0] >> rsh));
				const uint32_t x1 = (bo == 0u) ? a1 : ((a1 << bo) | (tp[wn1] >> rsh));
				const float4   xv = x4[(jt << 2) | cg];
				const uint32_t A0 = x0 * k0_c, B0 = x0 * k1_c;
				const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
				acc0 = fitq_fma_u8x4(xv, (c0 << 2) + 3u * ((tp[fi0] >> fsh) & 0x0F0F0F0Fu), centre, acc0);
				const uint32_t A1 = x1 * k0_c, B1 = x1 * k1_c;
				const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);
				acc1 = fitq_fma_u8x4(xv, (c1 << 2) + 3u * ((tp[fi1] >> fsh) & 0x0F0F0F0Fu), centre, acc1);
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
				acc.x = fmaf(xv0.x, static_cast<float>(static_cast<int32_t>(u0_0.x) - 128), acc.x);
				acc.x = fmaf(xv0.y, static_cast<float>(static_cast<int32_t>(u0_0.y) - 128), acc.x);
				acc.x = fmaf(xv0.z, static_cast<float>(static_cast<int32_t>(u0_0.z) - 128), acc.x);
				acc.x = fmaf(xv0.w, static_cast<float>(static_cast<int32_t>(u0_0.w) - 128), acc.x);
				acc.y = fmaf(xv0.x, static_cast<float>(static_cast<int32_t>(u1_0.x) - 128), acc.y);
				acc.y = fmaf(xv0.y, static_cast<float>(static_cast<int32_t>(u1_0.y) - 128), acc.y);
				acc.y = fmaf(xv0.z, static_cast<float>(static_cast<int32_t>(u1_0.z) - 128), acc.y);
				acc.y = fmaf(xv0.w, static_cast<float>(static_cast<int32_t>(u1_0.w) - 128), acc.y);
				acc.x = fmaf(xv1.x, static_cast<float>(static_cast<int32_t>(u0_1.x) - 128), acc.x);
				acc.x = fmaf(xv1.y, static_cast<float>(static_cast<int32_t>(u0_1.y) - 128), acc.x);
				acc.x = fmaf(xv1.z, static_cast<float>(static_cast<int32_t>(u0_1.z) - 128), acc.x);
				acc.x = fmaf(xv1.w, static_cast<float>(static_cast<int32_t>(u0_1.w) - 128), acc.x);
				acc.y = fmaf(xv1.x, static_cast<float>(static_cast<int32_t>(u1_1.x) - 128), acc.y);
				acc.y = fmaf(xv1.y, static_cast<float>(static_cast<int32_t>(u1_1.y) - 128), acc.y);
				acc.y = fmaf(xv1.z, static_cast<float>(static_cast<int32_t>(u1_1.z) - 128), acc.y);
				acc.y = fmaf(xv1.w, static_cast<float>(static_cast<int32_t>(u1_1.w) - 128), acc.y);
			}
			if (g < n_vec4) {
				const uchar4 u0 = rp4_0[g];
				const uchar4 u1 = rp4_1[g];
				const float4 xv = x4[g];
				acc.x = fmaf(xv.x, static_cast<float>(static_cast<int32_t>(u0.x) - 128), acc.x);
				acc.x = fmaf(xv.y, static_cast<float>(static_cast<int32_t>(u0.y) - 128), acc.x);
				acc.x = fmaf(xv.z, static_cast<float>(static_cast<int32_t>(u0.z) - 128), acc.x);
				acc.x = fmaf(xv.w, static_cast<float>(static_cast<int32_t>(u0.w) - 128), acc.x);
				acc.y = fmaf(xv.x, static_cast<float>(static_cast<int32_t>(u1.x) - 128), acc.y);
				acc.y = fmaf(xv.y, static_cast<float>(static_cast<int32_t>(u1.y) - 128), acc.y);
				acc.y = fmaf(xv.z, static_cast<float>(static_cast<int32_t>(u1.z) - 128), acc.y);
				acc.y = fmaf(xv.w, static_cast<float>(static_cast<int32_t>(u1.w) - 128), acc.y);
			}
		} else {
			for (uint32_t g = (sg << 2) | cg; g < n_vec4; g += g_step1) {
				const uchar4   u0 = rp4_0[g];
				const uchar4   u1 = rp4_1[g];
				const uint32_t k  = g << 2;
				const float4   xv = make_float4(x_rot[k + 0u], x_rot[k + 1u], x_rot[k + 2u], x_rot[k + 3u]);
				acc.x = fmaf(xv.x, static_cast<float>(static_cast<int32_t>(u0.x) - 128), acc.x);
				acc.x = fmaf(xv.y, static_cast<float>(static_cast<int32_t>(u0.y) - 128), acc.x);
				acc.x = fmaf(xv.z, static_cast<float>(static_cast<int32_t>(u0.z) - 128), acc.x);
				acc.x = fmaf(xv.w, static_cast<float>(static_cast<int32_t>(u0.w) - 128), acc.x);
				acc.y = fmaf(xv.x, static_cast<float>(static_cast<int32_t>(u1.x) - 128), acc.y);
				acc.y = fmaf(xv.y, static_cast<float>(static_cast<int32_t>(u1.y) - 128), acc.y);
				acc.y = fmaf(xv.z, static_cast<float>(static_cast<int32_t>(u1.z) - 128), acc.y);
				acc.y = fmaf(xv.w, static_cast<float>(static_cast<int32_t>(u1.w) - 128), acc.y);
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
	if (kind == FITQ_KIND_PLAIN8 || kind == FITQ_KIND_INT8ROW) {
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
	if (kind == FITQ_KIND_PACKEDROW) {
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

	/* FITQ_KIND_PACKED: 16x16 row-major trellis tiles */
	const uint32_t tr          = row >> 4;
	const uint32_t lr          = row & 15u;
	const uint32_t n_ktiles    = K >> 4;
	const uint32_t total_steps = n_ktiles << 2;
	const uint8_t *strip       = W + static_cast<uint64_t>(tr) * w_row_bytes;
	float          acc         = 0.0f;
	for (uint32_t g = lane; g < total_steps; g += 32u) {
		const uint32_t  jt   = g >> 2;
		const uint32_t  cg   = g & 3u;
		const uint32_t  step = (lr << 2) | cg;
		const uint32_t *tp   = reinterpret_cast<const uint32_t *>(strip + static_cast<uint64_t>(jt) * w_words * 4ull);
		const uint32_t  qw   = fitq_decode_tile_step(tp, code, step);
		const uint32_t  k    = (jt << 4) + (cg << 2);
		acc = fmaf(x_rot[k + 0u], static_cast<float>(qw & 0xFFu)         - centre, acc);
		acc = fmaf(x_rot[k + 1u], static_cast<float>((qw >> 8) & 0xFFu)  - centre, acc);
		acc = fmaf(x_rot[k + 2u], static_cast<float>((qw >> 16) & 0xFFu) - centre, acc);
		acc = fmaf(x_rot[k + 3u], static_cast<float>((qw >> 24) & 0xFFu) - centre, acc);
	}
	return (wave32_sum(acc) * unit_f32) * sr;
}

extern "C" __global__ __launch_bounds__(128) void matmul_fitq_gemv(
	const float    *X_rot,
	const uint8_t  *W,
	const uint16_t *s_row,
	const uint32_t *out_signs,
	const float    *bias,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        w_row_bytes,
	uint32_t        kind,
	uint32_t        code,
	uint32_t        rot_out,
	uint32_t        w_words,
	float           unit_f32,
	uint32_t        has_bias,
	uint32_t        out_signs_phase)
{
	(void)out_signs;
	(void)out_signs_phase;
	const uint32_t tok = blockIdx.y;
	if (tok >= n_tokens)
		return;

	const uint32_t tid          = threadIdx.x;
	const uint32_t sg           = tid >> 5;
	const uint32_t lane         = tid & 31u;
	const float   *xrow         = X_rot + static_cast<uint64_t>(tok) * K;
	float         *yrow         = Y + static_cast<uint64_t>(tok) * R;
	const uint32_t add_bias_now = (rot_out <= 1u) ? has_bias : 0u;

	__shared__ float sh_acc[64];
	if (kind == FITQ_KIND_PACKED) {
		const uint32_t row0 = blockIdx.x * 16u;
		if (row0 >= R)
			return;
		fitq_dot_16rows_wg(W, s_row, xrow, yrow, bias, add_bias_now,
				   row0, row0, K, w_row_bytes,
				   kind, code, unit_f32, w_words, sg, blockDim.x >> 5, lane, sh_acc);
		return;
	}

	const uint32_t r = blockIdx.x * 4u + sg;
	if (r >= R)
		return;
	float v = fitq_dot_row_wave32(W, s_row, xrow, r, K, w_row_bytes,
				      kind, code, unit_f32, w_words, lane);
	if (lane == 0u) {
		if (add_bias_now != 0u)
			v += bias[r];
		yrow[r] = v;
	}
}

/* -------------------------------------------------------------------------- */
/* 5. RDNA 4 (gfx1201) 64x64 FP16 WMMA prefill GEMM (uses hip_wmma.hip)       */
/*    Grid: (ceil(R / 64), ceil(n_tokens / 64), 1), Block: (128, 1, 1)        */
/* -------------------------------------------------------------------------- */

/*
 * Compile-time code-specialized 64 x 32 B-tile loader for FITQ_KIND_PACKED (n0 % 16 == 0).
 * Because 128 threads step rr by +16 (4 iterations per thread), lr = rr & 15 and cg = tid & 7 are
 * invariant across all 4 iterations: bit-extraction offsets and SWAR multipliers are hoisted once
 * per thread, dequant uses a single FMA per element, and sh_B writes use 64-bit uint2 packs.
 */
template <uint32_t CODE>
__device__ __forceinline__ void fitq_wmma_load_b_tile_packed_f16(
	_Float16       *sh_B,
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
			_Float16      *dst = sh_B + rr * WMMA_LDS + c0;
			if (r >= R) {
				const uint2 z = make_uint2(0u, 0u);
				__builtin_memcpy(dst, &z, sizeof(z));
				continue;
			}
			const uint32_t *tp = reinterpret_cast<const uint32_t *>(tp_bytes);
			const uint32_t  a  = tp[wi];
			const uint32_t  x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
			const uint32_t  r1 = x * syav_k;
			const uint32_t  y  = r1 & 0x87878787u;
			const uint32_t  qw = (y + (y << 4)) + r1;
			const float     sc = unit_f32 * f16_bits_to_f32(s_row[r]);
			const float     bc = -centre * sc;
			uint2 pk;
			pk.x = wmma_pack2<_Float16>(fmaf(static_cast<float>(qw & 0xFFu), sc, bc),
						    fmaf(static_cast<float>((qw >> 8) & 0xFFu), sc, bc));
			pk.y = wmma_pack2<_Float16>(fmaf(static_cast<float>((qw >> 16) & 0xFFu), sc, bc),
						    fmaf(static_cast<float>((qw >> 24) & 0xFFu), sc, bc));
			__builtin_memcpy(dst, &pk, sizeof(pk));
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
			_Float16      *dst = sh_B + rr * WMMA_LDS + c0;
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
			const uint32_t  A  = x * k0_c;
			const uint32_t  cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
			const uint32_t  fv = (tp[fi] >> fsh) & 0x03030303u;
			const uint32_t  qw = cv + (fv << 2);
			const float     sc = unit_f32 * f16_bits_to_f32(s_row[r]);
			const float     bc = -centre * sc;
			uint2 pk;
			pk.x = wmma_pack2<_Float16>(fmaf(static_cast<float>(qw & 0xFFu), sc, bc),
						    fmaf(static_cast<float>((qw >> 8) & 0xFFu), sc, bc));
			pk.y = wmma_pack2<_Float16>(fmaf(static_cast<float>((qw >> 16) & 0xFFu), sc, bc),
						    fmaf(static_cast<float>((qw >> 24) & 0xFFu), sc, bc));
			__builtin_memcpy(dst, &pk, sizeof(pk));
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
				_Float16      *dst = sh_B + rr * WMMA_LDS + c0;
				if (r >= R) {
					const uint2 z = make_uint2(0u, 0u);
					__builtin_memcpy(dst, &z, sizeof(z));
					continue;
				}
				const uint32_t *tp = reinterpret_cast<const uint32_t *>(tp_bytes);
				const uint32_t  a  = tp[wi];
				const uint32_t  x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
				const uint32_t  A  = x * k0_c;
				const uint32_t  B  = x * k1_c;
				const uint32_t  cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
				const uint32_t  fv = (tp[fi] >> fsh) & 0x03030303u;
				const uint32_t  qw = cv + (fv << 2);
				const float     sc = unit_f32 * f16_bits_to_f32(s_row[r]);
				const float     bc = -centre * sc;
				uint2 pk;
				pk.x = wmma_pack2<_Float16>(fmaf(static_cast<float>(qw & 0xFFu), sc, bc),
							    fmaf(static_cast<float>((qw >> 8) & 0xFFu), sc, bc));
				pk.y = wmma_pack2<_Float16>(fmaf(static_cast<float>((qw >> 16) & 0xFFu), sc, bc),
							    fmaf(static_cast<float>((qw >> 24) & 0xFFu), sc, bc));
				__builtin_memcpy(dst, &pk, sizeof(pk));
			}
		} else if constexpr (CODE == FITQ_CODE_T5) {
			const uint32_t g   = step >> 3;
			const uint32_t s   = step & 7u;
			const uint32_t fb  = 16u + 3u * g;
			uint32_t fi0 = fb, sh0 = 0u, m0 = 0x07070707u;
			uint32_t fi1 = fb, sh1 = 0u, m1 = 0u;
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
			for (uint32_t it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
				const uint32_t rr  = rr0 + (it << 4);
				const uint32_t r   = n0 + rr;
				_Float16      *dst = sh_B + rr * WMMA_LDS + c0;
				if (r >= R) {
					const uint2 z = make_uint2(0u, 0u);
					__builtin_memcpy(dst, &z, sizeof(z));
					continue;
				}
				const uint32_t *tp = reinterpret_cast<const uint32_t *>(tp_bytes);
				const uint32_t  a  = tp[wi];
				const uint32_t  x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
				const uint32_t  A  = x * k0_c;
				const uint32_t  B  = x * k1_c;
				const uint32_t  cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
				uint32_t        fv = (tp[fi0] >> sh0) & m0;
				if (two_words)
					fv |= (tp[fi1] >> sh1) & m1;
				const uint32_t  qw = (cv << 2) + 7u * fv;
				const float     sc = unit_f32 * f16_bits_to_f32(s_row[r]);
				const float     bc = -centre * sc;
				uint2 pk;
				pk.x = wmma_pack2<_Float16>(fmaf(static_cast<float>(qw & 0xFFu), sc, bc),
							    fmaf(static_cast<float>((qw >> 8) & 0xFFu), sc, bc));
				pk.y = wmma_pack2<_Float16>(fmaf(static_cast<float>((qw >> 16) & 0xFFu), sc, bc),
							    fmaf(static_cast<float>((qw >> 24) & 0xFFu), sc, bc));
				__builtin_memcpy(dst, &pk, sizeof(pk));
			}
		} else {
			const uint32_t fi  = 16u + (step >> 1);
			const uint32_t fsh = (step & 1u) << 2;
#pragma unroll
			for (uint32_t it = 0u; it < 4u; it++, tp_bytes += w_row_bytes) {
				const uint32_t rr  = rr0 + (it << 4);
				const uint32_t r   = n0 + rr;
				_Float16      *dst = sh_B + rr * WMMA_LDS + c0;
				if (r >= R) {
					const uint2 z = make_uint2(0u, 0u);
					__builtin_memcpy(dst, &z, sizeof(z));
					continue;
				}
				const uint32_t *tp = reinterpret_cast<const uint32_t *>(tp_bytes);
				const uint32_t  a  = tp[wi];
				const uint32_t  x  = (bo == 0u) ? a : ((a << bo) | (tp[wn] >> rsh));
				const uint32_t  A  = x * k0_c;
				const uint32_t  B  = x * k1_c;
				const uint32_t  cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
				const uint32_t  fv = (tp[fi] >> fsh) & 0x0F0F0F0Fu;
				const uint32_t  qw = (cv << 2) + 3u * fv;
				const float     sc = unit_f32 * f16_bits_to_f32(s_row[r]);
				const float     bc = -centre * sc;
				uint2 pk;
				pk.x = wmma_pack2<_Float16>(fmaf(static_cast<float>(qw & 0xFFu), sc, bc),
							    fmaf(static_cast<float>((qw >> 8) & 0xFFu), sc, bc));
				pk.y = wmma_pack2<_Float16>(fmaf(static_cast<float>((qw >> 16) & 0xFFu), sc, bc),
							    fmaf(static_cast<float>((qw >> 24) & 0xFFu), sc, bc));
				__builtin_memcpy(dst, &pk, sizeof(pk));
			}
		}
	}
}

__device__ __forceinline__ void fitq_wmma_load_b_tile_f16(
	_Float16       *sh_B,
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
		_Float16      *dst = sh_B + rr * WMMA_LDS + c0;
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
		pk.x = wmma_pack2<_Float16>(v0, v1);
		pk.y = wmma_pack2<_Float16>(v2, v3);
		__builtin_memcpy(dst, &pk, sizeof(pk));
	}
}

/*
 * Exact zero-loss INT8 B-tile loader for RDNA 4 v_wmma_i32_16x16x16_iu8 (383 TOPS).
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

extern "C" __global__ __launch_bounds__(128) void matmul_fitq_wmma(
	const float    *X_rot,
	const uint8_t  *W,
	const uint16_t *s_row,
	const float    *bias,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        w_row_bytes,
	uint32_t        kind,
	uint32_t        code,
	uint32_t        rot_out,
	uint32_t        w_words,
	float           unit_f32,
	uint32_t        has_bias)
{
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;

	const uint32_t rows_valid   = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;
	/* When rot_out > 1, bias is deferred to the fitq_rotate_out epilogue. */
	const uint32_t add_bias_now = (rot_out <= 1u) ? has_bias : 0u;

	const bool  has_centre   = (kind == FITQ_KIND_PACKED || kind == FITQ_KIND_PACKEDROW);
	const float delta_centre = has_centre ? (128.0f - fitq_centre_f32(code)) : 0.0f;
	const float eff_unit     = has_centre ? unit_f32 : 1.0f;
	hip_wmma_gemm_block_i8(
		X_rot + static_cast<uint64_t>(m0) * K,
		rows_valid, K, has_centre,
		[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
			fitq_wmma_load_b_tile_i8(sh_B, W, n0, R, k0, K,
						 w_row_bytes, kind, code, w_words, tid);
		},
		[&](const f32x8 (&c)[2][2], const float *sh_a_sum, uint32_t wave, uint32_t lane) {
			fitq_wmma_epilogue_store_i8(
				Y + static_cast<uint64_t>(m0) * R, R, s_row, bias, add_bias_now,
				eff_unit, delta_centre, c, sh_a_sum, rows_valid, n0, R, wave, lane);
		});
}

/* -------------------------------------------------------------------------- */
/* 6. MoE per-(token, slot) input rotation pre-pass (uniform & mixed experts) */
/*    Grid: (max_blocks, n_tokens * top_k, 1), Block: (256, 1, 1)             */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void fitq_rotate_in_moe(
	const float    *X_in,
	const uint8_t  *W_exp,
	const uint32_t *sign_in,
	const int32_t  *expert_ids,
	float          *X_rot,
	uint64_t        w_exp_stride,
	uint64_t        si_exp_stride,
	uint32_t        n_tokens,
	uint32_t        top_k,
	uint32_t        K,
	uint32_t        tok_offset,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        base_flags,
	uint32_t        is_mixed,
	uint32_t        input_is_per_slot,
	uint32_t        out_elem_offset)
{
	const uint32_t local_tk = blockIdx.y;
	if (local_tk >= n_tokens * top_k)
		return;
	const uint32_t tok_local = local_tk / top_k;
	const uint32_t slot      = local_tk - tok_local * top_k;
	const uint32_t global_tk = (tok_offset + tok_local) * top_k + slot;
	const int32_t  exp_id    = expert_ids[global_tk];
	if (exp_id < static_cast<int32_t>(exp_start) || exp_id >= static_cast<int32_t>(exp_end))
		return;
	const uint32_t local_exp = static_cast<uint32_t>(exp_id) - exp_start;
	const uint32_t tid       = threadIdx.x;

	uint32_t flags = base_flags;
	if (is_mixed != 0u) {
		const FitqHipExpertMeta *em = reinterpret_cast<const FitqHipExpertMeta *>(
			W_exp + static_cast<uint64_t>(local_exp) * w_exp_stride);
		flags = em->flags;
	}
	const uint32_t rot_in = 1u << ((flags >> 6) & 0xFu);
	const float   *xrow   = (input_is_per_slot != 0u)
					? (X_in + static_cast<uint64_t>(global_tk) * K)
					: (X_in + static_cast<uint64_t>(tok_offset + tok_local) * K);
	float         *orow   = X_rot + static_cast<uint64_t>(out_elem_offset) + static_cast<uint64_t>(local_tk) * K;

	const uint32_t tg_size = blockDim.x;
	if (rot_in <= 1u) {
		if (blockIdx.x == 0u) {
			for (uint32_t i = tid; i < K; i += tg_size)
				orow[i] = xrow[i];
		}
		return;
	}

	const uint32_t *si = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(sign_in) + static_cast<uint64_t>(local_exp) * si_exp_stride);
	if (rot_in <= 128u) {
		const uint32_t n_chunks = (K + 127u) >> 7;
		const uint32_t n_waves  = tg_size >> 5;
		const uint32_t sg       = tid >> 5;
		const uint32_t lane     = tid & 31u;
		for (uint32_t c = blockIdx.x * n_waves + sg; c < n_chunks; c += gridDim.x * n_waves) {
			const uint32_t b0 = c << 7;
			float          v[4];
#pragma unroll
			for (uint32_t i = 0u; i < 4u; i++) {
				const uint32_t k = b0 + (lane << 2) + i;
				v[i] = (k < K) ? (xrow[k] * fitq_sign_bit(si, k)) : 0.0f;
			}
			fitq_wave32_fwht_4(v, rot_in, lane);
#pragma unroll
			for (uint32_t i = 0u; i < 4u; i++) {
				const uint32_t k = b0 + (lane << 2) + i;
				if (k < K)
					orow[k] = v[i];
			}
		}
		return;
	}

	extern __shared__ float sh[];
	const uint32_t n_blocks = K / rot_in;
	for (uint32_t blk_idx = blockIdx.x; blk_idx < n_blocks; blk_idx += gridDim.x) {
		const uint32_t b0 = blk_idx * rot_in;
		fitq_lds_fwht_large_store(sh, xrow, si, orow, b0, rot_in, 1u, tid, tg_size);
		__syncthreads();
	}
}

/* -------------------------------------------------------------------------- */
/* 7. MoE gate+up SwiGLU (separate or fused_gate_up, uniform or mixed)        */
/*    Grid: (ceil(d_ff_exp / 128), n_tokens * top_k, 1), Block: (128, 1, 1)   */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void fitq_resolve_expert(
	const uint8_t  *W_base,
	uint64_t        w_stride,
	uint32_t        local_exp,
	uint32_t        base_flags,
	uint32_t        base_rb,
	uint32_t        base_w_words,
	float           base_unit,
	uint32_t        K,
	const uint8_t *&out_w,
	uint32_t       &out_kind,
	uint32_t       &out_code,
	uint32_t       &out_rot_out,
	uint32_t       &out_rb,
	uint32_t       &out_w_words,
	float          &out_unit)
{
	const uint8_t *ebase = W_base + static_cast<uint64_t>(local_exp) * w_stride;
	if ((base_flags & FITQ_FLAG_MIXED_EXP) != 0u) {
		const FitqHipExpertMeta *em = reinterpret_cast<const FitqHipExpertMeta *>(ebase);
		const uint32_t           ef = em->flags;
		out_w       = ebase + 16ull;
		out_kind    = ef & 0x7u;
		out_code    = (ef >> 3) & 0x7u;
		out_rot_out = 1u << ((ef >> 10) & 0x7u);
		out_w_words = em->w_words;
		out_rb      = (out_kind == FITQ_KIND_PACKED) ? ((K >> 4) * out_w_words * 4u) : K;
		out_unit    = __uint_as_float(em->unit_f32_bits);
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

/* In-register H_{rot_out} + out_signs on 4 elements per lane (128 elements/wave32). */
__device__ __forceinline__ void fitq_wave32_rot_out_128(
	float          (&v)[4],
	const uint32_t *out_signs,
	uint32_t        row_base,
	uint32_t        total_rows,
	uint32_t        rot_out,
	uint32_t        lane)
{
	if (rot_out <= 1u)
		return;
	fitq_wave32_fwht_4(v, rot_out, lane);
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t r = row_base + (lane << 2) + i;
		if (r < total_rows)
			v[i] *= fitq_sign_bit(out_signs, r);
	}
}

/* -------------------------------------------------------------------------- */
/* 7a. High-occupancy MoE gate+up raw GEMV -> raw_out[local_tk, 2 * R]        */
/*     Grid: ((2 * R) / 16, n_tokens * top_k, 1), Block: (32 or 128, 1, 1)    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_gate_up_gemv_fitq(
	const float    *X_rot,
	const uint8_t  *gate_w,
	const uint16_t *gate_s,
	const uint8_t  *up_w,
	const uint16_t *up_s,
	const int32_t  *expert_ids,
	float          *raw_out,
	uint64_t        g_w_stride,
	uint64_t        g_s_stride,
	uint64_t        u_w_stride,
	uint64_t        u_s_stride,
	uint32_t        n_tokens,
	uint32_t        top_k,
	uint32_t        K,
	uint32_t        R,
	uint32_t        tok_offset,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        fused_gate_up,
	uint32_t        g_flags,
	uint32_t        g_w_row_bytes,
	uint32_t        g_w_words,
	float           g_unit_f32,
	uint32_t        u_flags,
	uint32_t        u_w_row_bytes,
	uint32_t        u_w_words,
	float           u_unit_f32,
	uint32_t        up_x_elem_offset,
	uint32_t        x_is_per_token)
{
	const uint32_t local_tk = blockIdx.y;
	if (local_tk >= n_tokens * top_k)
		return;
	const uint32_t row0       = blockIdx.x * 16u;
	const uint32_t total_rows = 2u * R;
	if (row0 >= total_rows)
		return;
	const uint32_t tok_local = local_tk / top_k;
	const uint32_t slot      = local_tk - tok_local * top_k;
	const uint32_t global_tk = (tok_offset + tok_local) * top_k + slot;
	const int32_t  exp_id    = expert_ids[global_tk];
	if (exp_id < static_cast<int32_t>(exp_start) || exp_id >= static_cast<int32_t>(exp_end))
		return;
	const uint32_t local_exp = static_cast<uint32_t>(exp_id) - exp_start;
	const uint32_t sg        = threadIdx.x >> 5;
	const uint32_t lane      = threadIdx.x & 31u;
	const bool     use_up   = (fused_gate_up == 0u) && (row0 >= R);
	const uint32_t mat_row0 = use_up ? (row0 - R) : row0;
	const float   *xrow     = (x_is_per_token != 0u)
					  ? (X_rot + static_cast<uint64_t>(tok_offset + tok_local) * K)
					  : (use_up ? (X_rot + static_cast<uint64_t>(up_x_elem_offset) +
						       static_cast<uint64_t>(local_tk) * K)
						    : (X_rot + static_cast<uint64_t>(local_tk) * K));

	const uint8_t  *ew = nullptr;
	uint32_t        ek = 0u, ec = 0u, ero = 1u, erb = 0u, eww = 0u;
	float           eunit = 1.0f;
	const uint16_t *es    = nullptr;
	if (!use_up) {
		fitq_resolve_expert(gate_w, g_w_stride, local_exp, g_flags,
				    g_w_row_bytes, g_w_words, g_unit_f32, K,
				    ew, ek, ec, ero, erb, eww, eunit);
		es = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(gate_s) +
							static_cast<uint64_t>(local_exp) * g_s_stride);
	} else {
		fitq_resolve_expert(up_w, u_w_stride, local_exp, u_flags,
				    u_w_row_bytes, u_w_words, u_unit_f32, K,
				    ew, ek, ec, ero, erb, eww, eunit);
		es = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(up_s) +
							static_cast<uint64_t>(local_exp) * u_s_stride);
	}

	__shared__ float sh_acc[64];
	float *dst_row = raw_out + static_cast<uint64_t>(local_tk) * total_rows;
	fitq_dot_16rows_wg(ew, es, xrow, dst_row, dst_row, 0u,
			   mat_row0, row0, K, erb, ek, ec, eunit, eww, sg, blockDim.x >> 5, lane, sh_acc);
}

/* -------------------------------------------------------------------------- */
/* 7b. L2-resident MoE gate+up rot_out + SwiGLU epilogue                      */
/*     Grid: (ceil(R / 128), n_tokens * top_k, 1), Block: (32, 1, 1)          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(32) void moe_gate_up_swiglu_fitq(
	const float    *raw_in,
	const uint8_t  *gate_w,
	const uint16_t *gate_s,
	const uint32_t *gate_so,
	const uint8_t  *up_w,
	const uint16_t *up_s,
	const uint32_t *up_so,
	const int32_t  *expert_ids,
	float          *moe_act,
	uint64_t        g_w_stride,
	uint64_t        g_s_stride,
	uint64_t        g_so_stride,
	uint64_t        u_w_stride,
	uint64_t        u_s_stride,
	uint64_t        u_so_stride,
	uint32_t        n_tokens,
	uint32_t        top_k,
	uint32_t        K,
	uint32_t        R,
	uint32_t        tok_offset,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        fused_gate_up,
	uint32_t        g_flags,
	uint32_t        g_w_row_bytes,
	uint32_t        g_w_words,
	float           g_unit_f32,
	uint32_t        u_flags,
	uint32_t        u_w_row_bytes,
	uint32_t        u_w_words,
	float           u_unit_f32,
	uint32_t        up_x_elem_offset,
	uint32_t        x_is_per_token)
{
	(void)gate_s;
	(void)up_s;
	(void)g_s_stride;
	(void)u_s_stride;
	(void)up_x_elem_offset;
	(void)x_is_per_token;

	const uint32_t local_tk = blockIdx.y;
	if (local_tk >= n_tokens * top_k)
		return;
	const uint32_t tok_local = local_tk / top_k;
	const uint32_t slot      = local_tk - tok_local * top_k;
	const uint32_t global_tk = (tok_offset + tok_local) * top_k + slot;
	const int32_t  exp_id    = expert_ids[global_tk];
	if (exp_id < static_cast<int32_t>(exp_start) || exp_id >= static_cast<int32_t>(exp_end))
		return;
	const uint32_t local_exp = static_cast<uint32_t>(exp_id) - exp_start;

	const uint32_t b0 = blockIdx.x * 128u;
	if (b0 >= R)
		return;

	const uint8_t *gw  = nullptr;
	uint32_t       gk = 0u, gc = 0u, gro = 1u, grb = 0u, gww = 0u;
	float          gunit = 1.0f;
	fitq_resolve_expert(gate_w, g_w_stride, local_exp, g_flags,
			    g_w_row_bytes, g_w_words, g_unit_f32, K,
			    gw, gk, gc, gro, grb, gww, gunit);
	const uint32_t *gso = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(gate_so) +
								 static_cast<uint64_t>(local_exp) * g_so_stride);

	uint32_t        uro = gro;
	const uint32_t *uso = gso;
	if (fused_gate_up == 0u) {
		const uint8_t *uw = nullptr;
		uint32_t       uk = 0u, uc = 0u, urb = 0u, uww = 0u;
		float          uunit = 1.0f;
		fitq_resolve_expert(up_w, u_w_stride, local_exp, u_flags,
				    u_w_row_bytes, u_w_words, u_unit_f32, K,
				    uw, uk, uc, uro, urb, uww, uunit);
		uso = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(up_so) +
							 static_cast<uint64_t>(local_exp) * u_so_stride);
	}

	const uint32_t total_rows = 2u * R;
	const float   *src_row    = raw_in + static_cast<uint64_t>(local_tk) * total_rows;
	const uint32_t up_row_off = R;
	const uint32_t up_delta   = (fused_gate_up != 0u && uro > 1u) ? (up_row_off & (uro - 1u)) : 0u;
	const uint32_t lane = threadIdx.x & 31u;
	if (up_delta == 0u) {
		float vg[4], vu[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			vg[i] = (r < R) ? src_row[r] : 0.0f;
			vu[i] = (r < R) ? src_row[up_row_off + r] : 0.0f;
		}
		fitq_wave32_rot_out_128(vg, gso, b0, R, gro, lane);
		fitq_wave32_rot_out_128(vu, uso, (fused_gate_up != 0u) ? (up_row_off + b0) : b0,
					(fused_gate_up != 0u) ? total_rows : R, uro, lane);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			if (r < R)
				moe_act[static_cast<uint64_t>(global_tk) * R + r] = silu_f32(vg[i]) * vu[i];
		}
		return;
	}

	/* Fused gate_up where rot_out crosses the gate/up boundary (R % rot_out != 0). */
	float          vg[4], u0[4], u1[4];
	const uint32_t u_aligned = (up_row_off + b0) & ~(uro - 1u);
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t rg = b0 + (lane << 2) + i;
		const uint32_t r0 = u_aligned + (lane << 2) + i;
		const uint32_t r1 = u_aligned + 128u + (lane << 2) + i;
		vg[i] = (rg < total_rows) ? src_row[rg] : 0.0f;
		u0[i] = (r0 < total_rows) ? src_row[r0] : 0.0f;
		u1[i] = (r1 < total_rows) ? src_row[r1] : 0.0f;
	}
	fitq_wave32_rot_out_128(vg, gso, b0, total_rows, gro, lane);
	fitq_wave32_rot_out_128(u0, uso, u_aligned, total_rows, uro, lane);
	fitq_wave32_rot_out_128(u1, uso, u_aligned + 128u, total_rows, uro, lane);

	__shared__ float sh_u[256];
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		sh_u[(lane << 2) + i]        = u0[i];
		sh_u[128u + (lane << 2) + i] = u1[i];
	}
	__syncthreads();
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t rg = b0 + (lane << 2) + i;
		if (rg < R)
			moe_act[static_cast<uint64_t>(global_tk) * R + rg] =
				silu_f32(vg[i]) * sh_u[up_delta + (lane << 2) + i];
	}
}

/* -------------------------------------------------------------------------- */
/* 8a. High-occupancy MoE down raw GEMV -> raw_out[local_tk, R]               */
/*     Grid: (R / 16, n_tokens * top_k, 1), Block: (32 or 128, 1, 1)          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_down_gemv_fitq(
	const float    *act_rot,
	const uint8_t  *down_w,
	const uint16_t *down_s,
	const int32_t  *expert_ids,
	float          *raw_out,
	uint64_t        w_stride,
	uint64_t        s_stride,
	uint32_t        n_tokens,
	uint32_t        top_k,
	uint32_t        K,
	uint32_t        R,
	uint32_t        tok_offset,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        flags,
	uint32_t        w_row_bytes,
	uint32_t        w_words,
	float           unit_f32,
	uint32_t        act_is_global_tk)
{
	const uint32_t local_tk = blockIdx.y;
	if (local_tk >= n_tokens * top_k)
		return;
	const uint32_t row0 = blockIdx.x * 16u;
	if (row0 >= R)
		return;
	const uint32_t tok_local = local_tk / top_k;
	const uint32_t slot      = local_tk - tok_local * top_k;
	const uint32_t global_tk = (tok_offset + tok_local) * top_k + slot;
	const int32_t  exp_id    = expert_ids[global_tk];
	if (exp_id < static_cast<int32_t>(exp_start) || exp_id >= static_cast<int32_t>(exp_end))
		return;
	const uint32_t local_exp = static_cast<uint32_t>(exp_id) - exp_start;
	const uint32_t sg        = threadIdx.x >> 5;
	const uint32_t lane      = threadIdx.x & 31u;
	const uint8_t *dw = nullptr;
	uint32_t       dk = 0u, dc = 0u, dro = 1u, drb = 0u, dww = 0u;
	float          dunit = 1.0f;
	fitq_resolve_expert(down_w, w_stride, local_exp, flags,
			    w_row_bytes, w_words, unit_f32, K,
			    dw, dk, dc, dro, drb, dww, dunit);
	const uint16_t *ds = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(down_s) +
								static_cast<uint64_t>(local_exp) * s_stride);

	const uint32_t act_tk  = (act_is_global_tk != 0u) ? global_tk : local_tk;
	const float   *xrow    = act_rot + static_cast<uint64_t>(act_tk) * K;
	__shared__ float sh_acc[64];
	float         *dst_row = raw_out + static_cast<uint64_t>(local_tk) * R;
	fitq_dot_16rows_wg(dw, ds, xrow, dst_row, dst_row, 0u,
			   row0, row0, K, drb, dk, dc, dunit, dww, sg, blockDim.x >> 5, lane, sh_acc);
}

/* -------------------------------------------------------------------------- */
/* 8b. L2-resident MoE down rot_out + atomic-free weighted reduction          */
/*     Grid: (ceil(R / 128), n_tokens, 1), Block: (32, 1, 1)                  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(32) void moe_down_weighted_reduce_fitq(
	const float    *raw_in,
	const uint8_t  *down_w,
	const uint16_t *down_s,
	const uint32_t *down_so,
	const int32_t  *expert_ids,
	const float    *expert_weights,
	float          *out_buf,
	uint64_t        w_stride,
	uint64_t        s_stride,
	uint64_t        so_stride,
	uint32_t        n_tokens,
	uint32_t        top_k,
	uint32_t        K,
	uint32_t        R,
	uint32_t        tok_offset,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        flags,
	uint32_t        w_row_bytes,
	uint32_t        w_words,
	float           unit_f32,
	uint32_t        act_is_global_tk)
{
	(void)down_s;
	(void)s_stride;
	(void)act_is_global_tk;

	const uint32_t tok_local = blockIdx.y;
	if (tok_local >= n_tokens)
		return;
	const uint32_t b0 = blockIdx.x * 128u;
	if (b0 >= R)
		return;

	const uint32_t lane       = threadIdx.x & 31u;
	const uint32_t tok_global = tok_offset + tok_local;
	float          accum[4]   = {0.0f, 0.0f, 0.0f, 0.0f};

	for (uint32_t slot = 0u; slot < top_k; slot++) {
		const uint32_t global_tk = tok_global * top_k + slot;
		const int32_t  exp_id    = expert_ids[global_tk];
		if (exp_id < static_cast<int32_t>(exp_start) || exp_id >= static_cast<int32_t>(exp_end))
			continue;
		const uint32_t local_exp = static_cast<uint32_t>(exp_id) - exp_start;
		const uint32_t local_tk  = tok_local * top_k + slot;

		const uint8_t *dw = nullptr;
		uint32_t       dk = 0u, dc = 0u, dro = 1u, drb = 0u, dww = 0u;
		float          dunit = 1.0f;
		fitq_resolve_expert(down_w, w_stride, local_exp, flags,
				    w_row_bytes, w_words, unit_f32, K,
				    dw, dk, dc, dro, drb, dww, dunit);
		const uint32_t *dso = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(down_so) +
									 static_cast<uint64_t>(local_exp) * so_stride);

		const float *src_row = raw_in + static_cast<uint64_t>(local_tk) * R;
		float        v[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			v[i] = (r < R) ? src_row[r] : 0.0f;
		}
		fitq_wave32_rot_out_128(v, dso, b0, R, dro, lane);
		const float ew = expert_weights[global_tk];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++)
			accum[i] = fmaf(ew, v[i], accum[i]);
	}

#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t r = b0 + (lane << 2) + i;
		if (r < R)
			out_buf[static_cast<uint64_t>(tok_global) * R + r] = accum[i];
	}
}

/* -------------------------------------------------------------------------- */
/* 9. Token-grouped MoE prefill (uniform & mixed-code experts, WMMA 64x64)    */
/*    - fitq_rotate_in_grouped:               rotates sorted rows per tile    */
/*    - moe_grouped_gate_up_fitq_wmma:        64x64 WMMA raw gate & up        */
/*    - moe_grouped_gate_up_swiglu_epilogue_fitq: in-place rot_out + SwiGLU   */
/*    - moe_grouped_down_fitq_wmma:           64x64 WMMA raw down             */
/*    - fitq_rotate_out_grouped:              in-place rot_out for down       */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void fitq_rotate_in_grouped(
	const float      *sorted_x,
	const uint8_t    *W_exp,
	const uint32_t   *sign_in,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *X_rot,
	uint64_t          w_exp_stride,
	uint64_t          si_exp_stride,
	uint32_t          K,
	uint32_t          base_flags,
	uint32_t          is_mixed,
	uint32_t          out_elem_offset)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u || blockIdx.x >= td.m_len)
		return;

	const uint32_t tid = threadIdx.x;
	uint32_t       flags = base_flags;
	if (is_mixed != 0u) {
		const FitqHipExpertMeta *em = reinterpret_cast<const FitqHipExpertMeta *>(
			W_exp + static_cast<uint64_t>(td.local_exp) * w_exp_stride);
		flags = em->flags;
	}
	const uint32_t  rot_in = 1u << ((flags >> 6) & 0xFu);
	const uint32_t *si     = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(sign_in) + static_cast<uint64_t>(td.local_exp) * si_exp_stride);

	extern __shared__ float sh[];
	const uint32_t tg_size = blockDim.x;
	const uint32_t n_waves = tg_size >> 5;
	const uint32_t sg      = tid >> 5;
	const uint32_t lane    = tid & 31u;
	for (uint32_t row = blockIdx.x; row < td.m_len; row += gridDim.x) {
		const uint32_t m    = td.m_start + row;
		const float   *xrow = sorted_x + static_cast<uint64_t>(m) * K;
		float         *orow = X_rot + static_cast<uint64_t>(out_elem_offset) + static_cast<uint64_t>(m) * K;
		if (rot_in <= 1u) {
			for (uint32_t i = tid; i < K; i += tg_size)
				orow[i] = xrow[i];
			continue;
		}
		if (rot_in <= 128u) {
			const uint32_t n_chunks = (K + 127u) >> 7;
			for (uint32_t c = sg; c < n_chunks; c += n_waves) {
				const uint32_t b0 = c << 7;
				float          v[4];
#pragma unroll
				for (uint32_t i = 0u; i < 4u; i++) {
					const uint32_t k = b0 + (lane << 2) + i;
					v[i] = (k < K) ? (xrow[k] * fitq_sign_bit(si, k)) : 0.0f;
				}
				fitq_wave32_fwht_4(v, rot_in, lane);
#pragma unroll
				for (uint32_t i = 0u; i < 4u; i++) {
					const uint32_t k = b0 + (lane << 2) + i;
					if (k < K)
						orow[k] = v[i];
				}
			}
			continue;
		}
		for (uint32_t b0 = 0u; b0 < K; b0 += rot_in) {
			fitq_lds_fwht_large_store(sh, xrow, si, orow, b0, rot_in, 1u, tid, tg_size);
			__syncthreads();
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void moe_grouped_gate_up_fitq_wmma(
	const float      *X_rot,
	const uint8_t    *gate_w,
	const uint16_t   *gate_s,
	const uint8_t    *up_w,
	const uint16_t   *up_s,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *raw_gate,
	float            *raw_up,
	uint64_t          g_w_stride,
	uint64_t          g_s_stride,
	uint64_t          u_w_stride,
	uint64_t          u_s_stride,
	uint32_t          K,
	uint32_t          R,
	uint32_t          fused_gate_up,
	uint32_t          g_flags,
	uint32_t          g_w_row_bytes,
	uint32_t          g_w_words,
	float             g_unit_f32,
	uint32_t          u_flags,
	uint32_t          u_w_row_bytes,
	uint32_t          u_w_words,
	float             u_unit_f32,
	uint32_t          up_x_elem_offset)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	if (n0 >= R)
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u)
		return;

	const uint8_t  *gw = nullptr, *uw = nullptr;
	uint32_t        gk = 0u, gc = 0u, gro = 1u, grb = 0u, gww = 0u;
	uint32_t        uk = 0u, uc = 0u, uro = 1u, urb = 0u, uww = 0u;
	float           gunit = 1.0f, uunit = 1.0f;
	fitq_resolve_expert(gate_w, g_w_stride, td.local_exp, g_flags,
			    g_w_row_bytes, g_w_words, g_unit_f32, K,
			    gw, gk, gc, gro, grb, gww, gunit);
	const uint16_t *gs = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(gate_s) +
								static_cast<uint64_t>(td.local_exp) * g_s_stride);
	const uint16_t *us = gs;
	if (fused_gate_up != 0u) {
		uw = gw; uk = gk; uc = gc; uro = gro; urb = grb; uww = gww; uunit = gunit;
	} else {
		fitq_resolve_expert(up_w, u_w_stride, td.local_exp, u_flags,
				    u_w_row_bytes, u_w_words, u_unit_f32, K,
				    uw, uk, uc, uro, urb, uww, uunit);
		us = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(up_s) +
							static_cast<uint64_t>(td.local_exp) * u_s_stride);
	}

	const uint32_t ur0        = (fused_gate_up != 0u) ? (R + n0) : n0;
	const uint32_t u_row_lim  = (fused_gate_up != 0u) ? (2u * R) : R;
	const float   *Xg         = X_rot + static_cast<uint64_t>(td.m_start) * K;
	float         *dst_g      = raw_gate + static_cast<uint64_t>(td.m_start) * R;
	float         *dst_u      = raw_up + static_cast<uint64_t>(td.m_start) * R;

	__shared__ int8_t sh_A[WMMA_BM * WMMA_I8_LDS] __attribute__((aligned(16)));
	__shared__ int8_t sh_Bg[WMMA_BN * WMMA_I8_LDS] __attribute__((aligned(16)));
	__shared__ int8_t sh_Bu[WMMA_BN * WMMA_I8_LDS] __attribute__((aligned(16)));
	__shared__ float  sh_a_sc[WMMA_BM] __attribute__((aligned(16)));
	__shared__ float  sh_a_sum[WMMA_BM] __attribute__((aligned(16)));

	const bool  g_has_c = (gk == FITQ_KIND_PACKED || gk == FITQ_KIND_PACKEDROW);
	const bool  u_has_c = (uk == FITQ_KIND_PACKED || uk == FITQ_KIND_PACKEDROW);
	const float g_dc    = g_has_c ? (128.0f - fitq_centre_f32(gc)) : 0.0f;
	const float u_dc    = u_has_c ? (128.0f - fitq_centre_f32(uc)) : 0.0f;
	const float g_eu    = g_has_c ? gunit : 1.0f;
	const float u_eu    = u_has_c ? uunit : 1.0f;

	const bool fuse_swiglu = (up_x_elem_offset == 0u) &&
				 ((g_flags & FITQ_FLAG_MIXED_EXP) == 0u) &&
				 ((u_flags & FITQ_FLAG_MIXED_EXP) == 0u) &&
				 (gro <= 1u) && (uro <= 1u);
	if (fuse_swiglu) {
		hip_wmma_gemm2_block_i8_lds(
			sh_A, sh_Bg, sh_Bu, sh_a_sc, sh_a_sum,
			Xg, td.m_len, K, g_has_c || u_has_c,
			[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
				fitq_wmma_load_b_tile_i8(sh_B, gw, n0, R, k0, K, grb, gk, gc, gww, tid);
			},
			[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
				fitq_wmma_load_b_tile_i8(sh_B, uw, ur0, u_row_lim, k0, K, urb, uk, uc, uww, tid);
			},
			[&](const f32x8 (&cg)[2][2], const f32x8 (&cu)[2][2], const float *a_sum,
			    uint32_t wave, uint32_t lane) {
				const uint32_t wm = wave >> 1;
				const uint32_t wn = wave & 1u;
				const bool g_centre = (a_sum != nullptr) && (g_dc != 0.0f);
				const bool u_centre = (a_sum != nullptr) && (u_dc != 0.0f);
#pragma unroll
				for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
					for (uint32_t fj = 0u; fj < 2u; fj++) {
						const uint32_t col = n0 + wn * 32u + fj * 16u + wmma_c_col(lane);
						if (col >= R)
							continue;
						const uint32_t ucol = (fused_gate_up != 0u) ? (R + col) : col;
						const float gsc = g_eu * f16_bits_to_f32(gs[col]);
						const float usc = u_eu * f16_bits_to_f32(us[ucol]);
#pragma unroll
						for (uint32_t e = 0u; e < 8u; e++) {
							const uint32_t row = wm * 32u + fi * 16u + wmma_c_row(lane, e);
							if (row < td.m_len) {
								const float gv = (g_centre ? fmaf(a_sum[row], g_dc, cg[fi][fj][e])
											   : cg[fi][fj][e]) * gsc;
								const float uv = (u_centre ? fmaf(a_sum[row], u_dc, cu[fi][fj][e])
											   : cu[fi][fj][e]) * usc;
								dst_g[static_cast<uint64_t>(row) * R + col] = silu_f32(gv) * uv;
							}
						}
					}
				}
			});
		return;
	}

	if (up_x_elem_offset == 0u) {
		hip_wmma_gemm2_block_i8_lds(
			sh_A, sh_Bg, sh_Bu, sh_a_sc, sh_a_sum,
			Xg, td.m_len, K, g_has_c || u_has_c,
			[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
				fitq_wmma_load_b_tile_i8(sh_B, gw, n0, R, k0, K, grb, gk, gc, gww, tid);
			},
			[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
				fitq_wmma_load_b_tile_i8(sh_B, uw, ur0, u_row_lim, k0, K, urb, uk, uc, uww, tid);
			},
			[&](const f32x8 (&cg)[2][2], const f32x8 (&cu)[2][2], const float *a_sum,
			    uint32_t wave, uint32_t lane) {
				fitq_wmma_epilogue_store_i8(dst_g, R, gs, nullptr, 0u, g_eu, g_dc,
							    cg, a_sum, td.m_len, n0, R, wave, lane);
				const uint16_t *us_off = (fused_gate_up != 0u) ? (us + R) : us;
				fitq_wmma_epilogue_store_i8(dst_u, R, us_off, nullptr, 0u, u_eu, u_dc,
							    cu, a_sum, td.m_len, n0, R, wave, lane);
			});
		return;
	}

	/* Separate gate / up rotations: two passes over the kernel-scope LDS (sh_Bu stays unused). */
	const float *Xu = X_rot + static_cast<uint64_t>(up_x_elem_offset) + static_cast<uint64_t>(td.m_start) * K;
	hip_wmma_gemm_block_i8_lds(
		sh_A, sh_Bg, sh_a_sc, sh_a_sum,
		Xg, td.m_len, K, g_has_c,
		[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
			fitq_wmma_load_b_tile_i8(sh_B, gw, n0, R, k0, K, grb, gk, gc, gww, tid);
		},
		[&](const f32x8 (&cg)[2][2], const float *a_sum, uint32_t wave, uint32_t lane) {
			fitq_wmma_epilogue_store_i8(dst_g, R, gs, nullptr, 0u, g_eu, g_dc,
						    cg, a_sum, td.m_len, n0, R, wave, lane);
		});
	__syncthreads(); /* every wave has read sh_a_sum in the gate epilogue before the up pass reuses the arrays */
	const uint16_t *us_off = (fused_gate_up != 0u) ? (us + R) : us;
	hip_wmma_gemm_block_i8_lds(
		sh_A, sh_Bg, sh_a_sc, sh_a_sum,
		Xu, td.m_len, K, u_has_c,
		[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
			fitq_wmma_load_b_tile_i8(sh_B, uw, ur0, u_row_lim, k0, K, urb, uk, uc, uww, tid);
		},
		[&](const f32x8 (&cu)[2][2], const float *a_sum, uint32_t wave, uint32_t lane) {
			fitq_wmma_epilogue_store_i8(dst_u, R, us_off, nullptr, 0u, u_eu, u_dc,
						    cu, a_sum, td.m_len, n0, R, wave, lane);
		});
}

extern "C" __global__ __launch_bounds__(128) void moe_grouped_gate_up_swiglu_epilogue_fitq(
	float            *sorted_act,
	const float      *raw_up,
	const uint8_t    *gate_w,
	const uint32_t   *gate_so,
	const uint8_t    *up_w,
	const uint32_t   *up_so,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	uint64_t          g_w_stride,
	uint64_t          g_so_stride,
	uint64_t          u_w_stride,
	uint64_t          u_so_stride,
	uint32_t          K,
	uint32_t          R,
	uint32_t          fused_gate_up,
	uint32_t          g_flags,
	uint32_t          g_w_row_bytes,
	uint32_t          g_w_words,
	float             g_unit_f32,
	uint32_t          u_flags,
	uint32_t          u_w_row_bytes,
	uint32_t          u_w_words,
	float             u_unit_f32)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const uint32_t b0 = blockIdx.x * 128u;
	if (b0 >= R)
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u)
		return;

	const uint32_t tid = threadIdx.x;
	const uint8_t *gw  = nullptr;
	uint32_t       gk = 0u, gc = 0u, gro = 1u, grb = 0u, gww = 0u;
	float          gunit = 1.0f;
	fitq_resolve_expert(gate_w, g_w_stride, td.local_exp, g_flags,
			    g_w_row_bytes, g_w_words, g_unit_f32, K,
			    gw, gk, gc, gro, grb, gww, gunit);
	const uint32_t *gso = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(gate_so) +
								 static_cast<uint64_t>(td.local_exp) * g_so_stride);
	uint32_t        uro = gro;
	const uint32_t *uso = gso;
	if (fused_gate_up == 0u) {
		const uint8_t *uw = nullptr;
		uint32_t       uk = 0u, uc = 0u, urb = 0u, uww = 0u;
		float          uunit = 1.0f;
		fitq_resolve_expert(up_w, u_w_stride, td.local_exp, u_flags,
				    u_w_row_bytes, u_w_words, u_unit_f32, K,
				    uw, uk, uc, uro, urb, uww, uunit);
		uso = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(up_so) +
							 static_cast<uint64_t>(td.local_exp) * u_so_stride);
	}

	const uint32_t u_sign_base  = (fused_gate_up != 0u) ? (R + b0) : b0;
	const uint32_t u_total_rows = (fused_gate_up != 0u) ? (2u * R) : R;
	const uint32_t sg           = tid >> 5;
	const uint32_t lane         = tid & 31u;

	for (uint32_t row = sg; row < td.m_len; row += 4u) {
		const uint64_t row_off = static_cast<uint64_t>(td.m_start + row) * R;
		float          vg[4], vu[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			vg[i] = (r < R) ? sorted_act[row_off + r] : 0.0f;
			vu[i] = (r < R) ? raw_up[row_off + r] : 0.0f;
		}
		fitq_wave32_rot_out_128(vg, gso, b0, R, gro, lane);
		fitq_wave32_rot_out_128(vu, uso, u_sign_base, u_total_rows, uro, lane);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			if (r < R)
				sorted_act[row_off + r] = silu_f32(vg[i]) * vu[i];
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void moe_grouped_down_fitq_wmma(
	const float      *act_rot,
	const uint8_t    *down_w,
	const uint16_t   *down_s,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *sorted_out,
	uint64_t          w_stride,
	uint64_t          s_stride,
	uint32_t          K,
	uint32_t          R,
	uint32_t          flags,
	uint32_t          w_row_bytes,
	uint32_t          w_words,
	float             unit_f32)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	if (n0 >= R)
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u)
		return;

	const uint8_t *dw = nullptr;
	uint32_t       dk = 0u, dc = 0u, dro = 1u, drb = 0u, dww = 0u;
	float          dunit = 1.0f;
	fitq_resolve_expert(down_w, w_stride, td.local_exp, flags,
			    w_row_bytes, w_words, unit_f32, K,
			    dw, dk, dc, dro, drb, dww, dunit);
	const uint16_t *ds = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(down_s) +
								static_cast<uint64_t>(td.local_exp) * s_stride);

	const bool  d_has_c = (dk == FITQ_KIND_PACKED || dk == FITQ_KIND_PACKEDROW);
	const float d_dc    = d_has_c ? (128.0f - fitq_centre_f32(dc)) : 0.0f;
	const float d_eu    = d_has_c ? dunit : 1.0f;
	hip_wmma_gemm_block_i8(
		act_rot + static_cast<uint64_t>(td.m_start) * K,
		td.m_len, K, d_has_c,
		[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
			fitq_wmma_load_b_tile_i8(sh_B, dw, n0, R, k0, K, drb, dk, dc, dww, tid);
		},
		[&](const f32x8 (&c)[2][2], const float *a_sum, uint32_t wave, uint32_t lane) {
			fitq_wmma_epilogue_store_i8(
				sorted_out + static_cast<uint64_t>(td.m_start) * R, R, ds,
				nullptr, 0u, d_eu, d_dc, c, a_sum, td.m_len, n0, R, wave, lane);
		});
}

/*
 * L3-pinned deterministic fixed-point int32/int64 device-local atomic FITQ MoE down projection
 * (for unrotated down weights where rot_out <= 1). Accumulates weighted outputs directly into
 * hipMalloc GDDR6/L3 acc_vram[tok, col] via __HIP_MEMORY_SCOPE_AGENT.
 */
extern "C" __global__ __launch_bounds__(128) void moe_grouped_down_fitq_wmma_acc_i32(
	const float      *act_rot,
	const uint8_t    *down_w,
	const uint16_t   *down_s,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	const uint32_t   *sorted_tok_idx,
	const float      *sorted_weights,
	int32_t          *acc_vram,
	HipMoeOvfEntry   *ovf_log,
	uint32_t         *ovf_count,
	uint64_t          w_stride,
	uint64_t          s_stride,
	uint32_t          K,
	uint32_t          R,
	uint32_t          top_k,
	uint32_t          flags,
	uint32_t          w_row_bytes,
	uint32_t          w_words,
	float             unit_f32)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	if (n0 >= R)
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u)
		return;

	const uint8_t *dw = nullptr;
	uint32_t       dk = 0u, dc = 0u, dro = 1u, drb = 0u, dww = 0u;
	float          dunit = 1.0f;
	fitq_resolve_expert(down_w, w_stride, td.local_exp, flags,
			    w_row_bytes, w_words, unit_f32, K,
			    dw, dk, dc, dro, drb, dww, dunit);
	const uint16_t *ds = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(down_s) +
								static_cast<uint64_t>(td.local_exp) * s_stride);

	const bool  d_has_c  = (dk == FITQ_KIND_PACKED || dk == FITQ_KIND_PACKEDROW);
	const float d_dc     = d_has_c ? (128.0f - fitq_centre_f32(dc)) : 0.0f;
	const float d_eu     = d_has_c ? dunit : 1.0f;
	const float fast_lim = hip_moe_fast_lim(top_k);
	hip_wmma_gemm_block_i8(
		act_rot + static_cast<uint64_t>(td.m_start) * K,
		td.m_len, K, d_has_c,
		[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
			fitq_wmma_load_b_tile_i8(sh_B, dw, n0, R, k0, K, drb, dk, dc, dww, tid);
		},
		[&](const f32x8 (&c)[2][2], const float *a_sum, uint32_t wave, uint32_t lane) {
			const uint32_t wm = wave >> 1;
			const uint32_t wn = wave & 1u;
			/* a_sum is nullptr when the format has no centre (d_has_c == false): skip the correction, never read it. */
			const bool apply_centre = (a_sum != nullptr) && (d_dc != 0.0f);
#pragma unroll
			for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
				for (uint32_t fj = 0u; fj < 2u; fj++) {
					const uint32_t col = n0 + wn * 32u + fj * 16u + wmma_c_col(lane);
					if (col >= R)
						continue;
					const float sc = d_eu * f16_bits_to_f32(ds[col]);
#pragma unroll
					for (uint32_t e = 0u; e < 8u; e++) {
						const uint32_t row = wm * 32u + fi * 16u + wmma_c_row(lane, e);
						if (row < td.m_len) {
							const uint32_t s   = td.m_start + row;
							const uint32_t tok = sorted_tok_idx[s];
							const float    wt  = sorted_weights[s];
							const float    raw = apply_centre ? fmaf(a_sum[row], d_dc, c[fi][fj][e]) : c[fi][fj][e];
							const float    val = raw * sc;
							hip_moe_acc_add_i32_agent(acc_vram, ovf_log, ovf_count,
										  tok * R + col, val * wt, fast_lim);
						}
					}
				}
			}
		});
}

extern "C" __global__ __launch_bounds__(128) void fitq_rotate_out_grouped(
	float            *sorted_out,
	const uint8_t    *down_w,
	const uint32_t   *down_so,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	uint64_t          w_stride,
	uint64_t          so_stride,
	uint32_t          K,
	uint32_t          R,
	uint32_t          flags,
	uint32_t          w_row_bytes,
	uint32_t          w_words,
	float             unit_f32)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const uint32_t b0 = blockIdx.x * 128u;
	if (b0 >= R)
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u)
		return;

	const uint32_t tid = threadIdx.x;
	const uint8_t *dw  = nullptr;
	uint32_t       dk = 0u, dc = 0u, dro = 1u, drb = 0u, dww = 0u;
	float          dunit = 1.0f;
	fitq_resolve_expert(down_w, w_stride, td.local_exp, flags,
			    w_row_bytes, w_words, unit_f32, K,
			    dw, dk, dc, dro, drb, dww, dunit);
	if (dro <= 1u)
		return;
	const uint32_t *dso = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(down_so) +
								 static_cast<uint64_t>(td.local_exp) * so_stride);

	const uint32_t sg   = tid >> 5;
	const uint32_t lane = tid & 31u;
	for (uint32_t row = sg; row < td.m_len; row += 4u) {
		const uint64_t row_off = static_cast<uint64_t>(td.m_start + row) * R;
		float          v[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			v[i] = (r < R) ? sorted_out[row_off + r] : 0.0f;
		}
		fitq_wave32_rot_out_128(v, dso, b0, R, dro, lane);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			if (r < R)
				sorted_out[row_off + r] = v[i];
		}
	}
}

#endif /* CINDER_QUANT_FITQ_HIP */
