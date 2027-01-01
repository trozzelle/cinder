/*
 * Cinder: kernels/metal/quant/quant_fitq_rot.metal
 *
 * Standalone FITQ input/output Hadamard rotation & embedding lookup kernels
 * for Metal 3.1.
 */
#ifndef CINDER_ENGINE_QUANT_FITQ_ROT_METAL
#define CINDER_ENGINE_QUANT_FITQ_ROT_METAL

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
		fitq_simd_rot_in_128(xrow, sign_in, orow, b0, p.K, p.rot_in, p.has_sign_in, tid & 31u);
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


#endif /* CINDER_ENGINE_QUANT_FITQ_ROT_METAL */
