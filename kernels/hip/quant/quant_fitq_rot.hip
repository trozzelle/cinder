/*
 * Cinder: kernels/hip/quant/quant_fitq_rot.hip
 *
 * Standalone FITQ input/output Hadamard rotation & embedding lookup kernels
 * for HIP 7.
 */
#ifndef CINDER_QUANT_FITQ_ROT_HIP
#define CINDER_QUANT_FITQ_ROT_HIP

#include "hip/core/hip_common.hip"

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
		fitq_wave32_rot_in_chunk128(xrow, sign_in, orow, b0, K, rot_in, has_sign_in, tid & 31u);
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


#endif /* CINDER_QUANT_FITQ_ROT_HIP */
