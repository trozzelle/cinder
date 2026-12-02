/*
 * Cinder: engine/kernels/quant_fp8.metal
 *
 * Native zero-copy 2-plane FP8 E4M3FN Metal 4 MSL kernels:
 *   - Plane 0: W      (device const uchar *) RowMajor FP8 E4M3FN weights [R, K]
 *   - Plane 1: scales (device const uchar *) F32 / F16 / BF16 multiplicative scales:
 *       * scale_layout == 0: InputVec  (per-tensor scalar)
 *       * scale_layout == 1: OutputVec (per-output-row [R])
 *       * scale_layout == 2: Tiled2D   (2D block-scaled [ceil((R + phase) / tile_r), ceil(K / tile_k)])
 */
#ifndef CINDER_ENGINE_QUANT_FP8_METAL
#define CINDER_ENGINE_QUANT_FP8_METAL

constant uint FP8_SCALE_INPUT_VEC  = 0u;
constant uint FP8_SCALE_OUTPUT_VEC = 1u;
constant uint FP8_SCALE_TILED_2D   = 2u;

/* Bit-exact IEEE/OCP FP8 E4M3FN -> FP32 decode (bias 7, max ±448.0, 0x7F/0xFF NaN). */
inline float fp8_e4m3fn_to_f32(uchar b)
{
	const uint s = uint(b & 0x80u) << 24;
	const uint e = uint((b >> 3) & 0x0Fu);
	const uint m = uint(b & 0x07u);
	if (e == 0u) {
		const float val = float(m) * (1.0f / 512.0f);
		return as_type<float>(as_type<uint>(val) | s);
	}
	if (e == 15u && m == 7u)
		return as_type<float>(s | 0x7FC00000u);
	return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
}

inline float fp8_load_scale(device const uchar *scales,
			    uint scale_dtype,
			    uint scale_layout,
			    uint row,
			    uint k_blk,
			    uint scale_row_elems,
			    uint tile_r,
			    uint tile_row_phase)
{
	if (scale_layout == FP8_SCALE_INPUT_VEC)
		return read_plane_scalar_f32(scales, scale_dtype, 0ul);
	if (scale_layout == FP8_SCALE_OUTPUT_VEC)
		return read_plane_scalar_f32(scales, scale_dtype, ulong(row));
	const ulong sr = (ulong(row) + ulong(tile_row_phase)) / ulong(tile_r);
	return read_plane_scalar_f32(scales, scale_dtype,
				     sr * ulong(scale_row_elems) + ulong(k_blk));
}

/* -------------------------------------------------------------------------- */
/* Vectorized simdgroup dot-product primitive (32 lanes -> scalar sum)        */
/* -------------------------------------------------------------------------- */

inline float dot_fp8_chunk_lane(device const float *x,
				device const uchar *w_base,
				ulong w_byte_off,
				uint len,
				uint lane)
{
	device const uchar *w = w_base + w_byte_off;
	float acc = 0.0f;
	if (((w_byte_off & 3ul) == 0ul) && (len >= 128u)) {
		const uint len4 = len >> 2;
		device const uchar4 *w4 = (device const uchar4 *)w;
		for (uint i = lane; i < len4; i += 32u) {
			const uchar4 qb = w4[i];
			const uint k = i << 2;
			acc = fma(x[k + 0u], fp8_e4m3fn_to_f32(qb.x), acc);
			acc = fma(x[k + 1u], fp8_e4m3fn_to_f32(qb.y), acc);
			acc = fma(x[k + 2u], fp8_e4m3fn_to_f32(qb.z), acc);
			acc = fma(x[k + 3u], fp8_e4m3fn_to_f32(qb.w), acc);
		}
		for (uint k = (len4 << 2) + lane; k < len; k += 32u)
			acc = fma(x[k], fp8_e4m3fn_to_f32(w[k]), acc);
	} else {
		for (uint k = lane; k < len; k += 32u)
			acc = fma(x[k], fp8_e4m3fn_to_f32(w[k]), acc);
	}
	return acc;
}

inline float dot_fp8_simd(device const float *x,
			  device const uchar *w_base,
			  ulong w_row_off,
			  device const uchar *scales,
			  uint row,
			  uint K,
			  uint scale_dtype,
			  uint scale_layout,
			  uint tile_r,
			  uint tile_k,
			  uint scale_row_elems,
			  uint tile_row_phase,
			  uint lane)
{
	if (scale_layout != FP8_SCALE_TILED_2D) {
		const float sc = fp8_load_scale(scales, scale_dtype, scale_layout,
						row, 0u, scale_row_elems, tile_r, tile_row_phase);
		const float acc = dot_fp8_chunk_lane(x, w_base, w_row_off, K, lane);
		return simd_sum(acc * sc);
	}

	float sum = 0.0f;
	for (uint kb = 0u, k0 = 0u; k0 < K; kb++, k0 += tile_k) {
		const float sc = fp8_load_scale(scales, scale_dtype, FP8_SCALE_TILED_2D,
						row, kb, scale_row_elems, tile_r, tile_row_phase);
		const uint blk_len = min(tile_k, K - k0);
		const float blk_acc = dot_fp8_chunk_lane(x + ulong(k0), w_base,
							 w_row_off + ulong(k0), blk_len, lane);
		sum = fma(sc, blk_acc, sum);
	}
	return simd_sum(sum);
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup_fp8: zero-copy 2-plane FP8 embedding lookup                */
/*    Grid: (ceil(d_model / 256), n_tokens, 1) TGs, 256 threads               */
/* -------------------------------------------------------------------------- */

kernel void embed_lookup_fp8(device const uchar          *W         [[buffer(0)]],
			     device const uchar          *scales    [[buffer(1)]],
			     device const int            *token_ids [[buffer(2)]],
			     device float                *out       [[buffer(3)]],
			     constant MetalFp8EmbedParams &p        [[buffer(4)]],
			     uint2 tgid                             [[threadgroup_position_in_grid]],
			     uint  tid                              [[thread_index_in_threadgroup]],
			     uint2 tg_size                          [[threads_per_threadgroup]])
{
	const uint t   = tgid.y;
	const uint col = tgid.x * tg_size.x + tid;
	if (t >= p.n_tokens || col >= p.d_model)
		return;

	const int raw_tok = token_ids[t];
	if (raw_tok < 0 || uint(raw_tok) >= p.vocab_size) {
		out[ulong(t) * ulong(p.d_model) + ulong(col)] = 0.0f;
		return;
	}
	const uint tok   = uint(raw_tok);
	const uchar wb   = W[ulong(tok) * ulong(p.d_model) + ulong(col)];
	const uint k_blk = (p.scale_layout == FP8_SCALE_TILED_2D) ? (col / p.tile_k) : 0u;
	const float sc   = fp8_load_scale(scales, p.scale_dtype, p.scale_layout,
					  tok, k_blk, p.scale_row_elems,
					  p.tile_r, p.tile_row_phase);
	out[ulong(t) * ulong(p.d_model) + ulong(col)] = fp8_e4m3fn_to_f32(wb) * sc;
}

/* -------------------------------------------------------------------------- */
/* 2. matmul_fp8_gemv: decode (n_tokens == 1), 1 simdgroup per output row     */
/*    Grid: (ceil(R / 4), 1, 1) TGs, 128 threads (4 simdgroups)               */
/* -------------------------------------------------------------------------- */

kernel void matmul_fp8_gemv(device const float           *X      [[buffer(0)]],
			    device const uchar           *W      [[buffer(1)]],
			    device const uchar           *scales [[buffer(2)]],
			    device const float           *bias   [[buffer(3)]],
			    device float                 *Y      [[buffer(4)]],
			    constant MetalFp8MatmulParams &p     [[buffer(5)]],
			    uint tgid                            [[threadgroup_position_in_grid]],
			    uint sg                              [[simdgroup_index_in_threadgroup]],
			    uint lane                            [[thread_index_in_simdgroup]],
			    uint n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint r = tgid * n_sg + sg;
	if (r >= p.R)
		return;

	const ulong w_row_off = ulong(r) * ulong(p.K);
	const float s = dot_fp8_simd(X, W, w_row_off, scales, r, p.K,
				     p.scale_dtype, p.scale_layout,
				     p.tile_r, p.tile_k, p.scale_row_elems,
				     p.tile_row_phase, lane);
	if (lane == 0u) {
		const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
		Y[r] = s + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 3. matmul_fp8_gemm: prefill (n_tokens > 1), 4-token tiled per simdgroup    */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1) TGs, 128 threads             */
/* -------------------------------------------------------------------------- */

inline void dot_fp8_chunk_4tok(device const float *x0,
			       device const float *x1,
			       device const float *x2,
			       device const float *x3,
			       device const uchar *w_base,
			       ulong w_byte_off,
			       uint len,
			       uint lane,
			       thread float &b0,
			       thread float &b1,
			       thread float &b2,
			       thread float &b3)
{
	device const uchar *w = w_base + w_byte_off;
	b0 = 0.0f;
	b1 = 0.0f;
	b2 = 0.0f;
	b3 = 0.0f;
	if (((w_byte_off & 3ul) == 0ul) && (len >= 128u)) {
		const uint len4 = len >> 2;
		device const uchar4 *w4 = (device const uchar4 *)w;
		for (uint i = lane; i < len4; i += 32u) {
			const uchar4 qb = w4[i];
			const float w0 = fp8_e4m3fn_to_f32(qb.x);
			const float w1 = fp8_e4m3fn_to_f32(qb.y);
			const float w2 = fp8_e4m3fn_to_f32(qb.z);
			const float w3 = fp8_e4m3fn_to_f32(qb.w);
			const uint k = i << 2;
			b0 = fma(x0[k + 0u], w0, b0);
			b1 = fma(x1[k + 0u], w0, b1);
			b2 = fma(x2[k + 0u], w0, b2);
			b3 = fma(x3[k + 0u], w0, b3);
			b0 = fma(x0[k + 1u], w1, b0);
			b1 = fma(x1[k + 1u], w1, b1);
			b2 = fma(x2[k + 1u], w1, b2);
			b3 = fma(x3[k + 1u], w1, b3);
			b0 = fma(x0[k + 2u], w2, b0);
			b1 = fma(x1[k + 2u], w2, b1);
			b2 = fma(x2[k + 2u], w2, b2);
			b3 = fma(x3[k + 2u], w2, b3);
			b0 = fma(x0[k + 3u], w3, b0);
			b1 = fma(x1[k + 3u], w3, b1);
			b2 = fma(x2[k + 3u], w3, b2);
			b3 = fma(x3[k + 3u], w3, b3);
		}
		for (uint k = (len4 << 2) + lane; k < len; k += 32u) {
			const float wv = fp8_e4m3fn_to_f32(w[k]);
			b0 = fma(x0[k], wv, b0);
			b1 = fma(x1[k], wv, b1);
			b2 = fma(x2[k], wv, b2);
			b3 = fma(x3[k], wv, b3);
		}
	} else {
		for (uint k = lane; k < len; k += 32u) {
			const float wv = fp8_e4m3fn_to_f32(w[k]);
			b0 = fma(x0[k], wv, b0);
			b1 = fma(x1[k], wv, b1);
			b2 = fma(x2[k], wv, b2);
			b3 = fma(x3[k], wv, b3);
		}
	}
}

kernel void matmul_fp8_gemm(device const float           *X      [[buffer(0)]],
			    device const uchar           *W      [[buffer(1)]],
			    device const uchar           *scales [[buffer(2)]],
			    device const float           *bias   [[buffer(3)]],
			    device float                 *Y      [[buffer(4)]],
			    constant MetalFp8MatmulParams &p     [[buffer(5)]],
			    uint2 tgid                           [[threadgroup_position_in_grid]],
			    uint  sg                             [[simdgroup_index_in_threadgroup]],
			    uint  lane                           [[thread_index_in_simdgroup]],
			    uint  n_sg                           [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;

	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong w_row_off = ulong(r) * ulong(p.K);
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;

	if (nt == 1u) {
		device const float *xt = X + ulong(t0) * ulong(p.K);
		const float s = dot_fp8_simd(xt, W, w_row_off, scales, r, p.K,
					     p.scale_dtype, p.scale_layout,
					     p.tile_r, p.tile_k, p.scale_row_elems,
					     p.tile_row_phase, lane);
		if (lane == 0u)
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = s + bv;
		return;
	}

	const ulong K64 = ulong(p.K);
	device const float *x0 = X + ulong(t0 + 0u) * K64;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K64;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K64;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K64;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	if (p.scale_layout != FP8_SCALE_TILED_2D) {
		const float sc = fp8_load_scale(scales, p.scale_dtype, p.scale_layout,
						r, 0u, p.scale_row_elems,
						p.tile_r, p.tile_row_phase);
		float b0, b1, b2, b3;
		dot_fp8_chunk_4tok(x0, x1, x2, x3, W, w_row_off, p.K, lane, b0, b1, b2, b3);
		s0 = sc * b0;
		s1 = sc * b1;
		s2 = sc * b2;
		s3 = sc * b3;
	} else {
		for (uint kb = 0u, k0 = 0u; k0 < p.K; kb++, k0 += p.tile_k) {
			const float sc = fp8_load_scale(scales, p.scale_dtype, FP8_SCALE_TILED_2D,
							r, kb, p.scale_row_elems,
							p.tile_r, p.tile_row_phase);
			const uint blk_len = min(p.tile_k, p.K - k0);
			float b0, b1, b2, b3;
			dot_fp8_chunk_4tok(x0 + ulong(k0), x1 + ulong(k0),
					   x2 + ulong(k0), x3 + ulong(k0),
					   W, w_row_off + ulong(k0), blk_len, lane,
					   b0, b1, b2, b3);
			s0 = fma(sc, b0, s0);
			s1 = fma(sc, b1, s1);
			s2 = fma(sc, b2, s2);
			s3 = fma(sc, b3, s3);
		}
	}

	s0 = simd_sum(s0);
	s1 = simd_sum(s1);
	s2 = simd_sum(s2);
	s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 4. moe_gate_up_swiglu_fp8: separate or fused FP8 MoE gate+up+SwiGLU        */
/*    Grid: (ceil(R / 4), n_tokens * top_k, 1) TGs, 128 threads               */
/* -------------------------------------------------------------------------- */

kernel void moe_gate_up_swiglu_fp8(device const float        *X          [[buffer(0)]],
				   device const uchar        *gate_w     [[buffer(1)]],
				   device const uchar        *gate_s     [[buffer(2)]],
				   device const uchar        *up_w       [[buffer(3)]],
				   device const uchar        *up_s       [[buffer(4)]],
				   device const int          *expert_ids [[buffer(5)]],
				   device float              *moe_act    [[buffer(6)]],
				   constant MetalFp8MoeParams &p         [[buffer(7)]],
				   uint2 tgid                            [[threadgroup_position_in_grid]],
				   uint  sg                              [[simdgroup_index_in_threadgroup]],
				   uint  lane                            [[thread_index_in_simdgroup]],
				   uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.R || tk >= p.n_tokens * p.top_k)
		return;

	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	const uint ur = (p.fused_gate_up != 0u) ? (p.R + r) : r;

	device const float *xt     = X + ulong(t) * ulong(p.K);
	const ulong g_w_off        = ulong(le) * p.g_w_stride + ulong(r)  * ulong(p.K);
	const ulong u_w_off        = ulong(le) * p.u_w_stride + ulong(ur) * ulong(p.K);
	device const uchar *g_sptr = gate_s + ulong(le) * p.g_s_stride;
	device const uchar *u_sptr = up_s   + ulong(le) * p.u_s_stride;

	const float g = dot_fp8_simd(xt, gate_w, g_w_off, g_sptr, r, p.K,
				     p.g_scale_dtype, p.g_scale_layout,
				     p.g_tile_r, p.g_tile_k, p.g_scale_row_elems, 0u, lane);
	const float u = dot_fp8_simd(xt, up_w, u_w_off, u_sptr, ur, p.K,
				     p.u_scale_dtype, p.u_scale_layout,
				     p.u_tile_r, p.u_tile_k, p.u_scale_row_elems, 0u, lane);
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.R) + ulong(r)] = silu_f32(g) * u;
}

/* -------------------------------------------------------------------------- */
/* 5. moe_down_weighted_reduce_fp8: FP8 MoE down projection + weighted sum    */
/*    Grid: (ceil(R / 4), n_tokens, 1) TGs, 128 threads                       */
/* -------------------------------------------------------------------------- */

kernel void moe_down_weighted_reduce_fp8(device const float        *moe_act        [[buffer(0)]],
					 device const uchar        *down_w         [[buffer(1)]],
					 device const uchar        *down_s         [[buffer(2)]],
					 device const int          *expert_ids     [[buffer(3)]],
					 device const float        *expert_weights [[buffer(4)]],
					 device float              *out            [[buffer(5)]],
					 constant MetalFp8MoeParams &p             [[buffer(6)]],
					 uint2 tgid                                [[threadgroup_position_in_grid]],
					 uint  sg                                  [[simdgroup_index_in_threadgroup]],
					 uint  lane                                [[thread_index_in_simdgroup]],
					 uint  n_sg                                [[simdgroups_per_threadgroup]])
{
	const uint r = tgid.x * n_sg + sg;
	const uint t = tgid.y;
	if (r >= p.R || t >= p.n_tokens)
		return;

	float acc = 0.0f;
	for (uint s = 0u; s < p.top_k; s++) {
		const ulong tk = ulong(t) * ulong(p.top_k) + ulong(s);
		const int eid = expert_ids[tk];
		if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
			continue;
		const uint le = uint(eid) - p.exp_start;
		device const float *act    = moe_act + tk * ulong(p.K);
		const ulong d_w_off        = ulong(le) * p.g_w_stride + ulong(r) * ulong(p.K);
		device const uchar *d_sptr = down_s + ulong(le) * p.g_s_stride;
		const float dv = dot_fp8_simd(act, down_w, d_w_off, d_sptr, r, p.K,
					      p.g_scale_dtype, p.g_scale_layout,
					      p.g_tile_r, p.g_tile_k, p.g_scale_row_elems,
					      0u, lane);
		acc = fma(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[ulong(t) * ulong(p.R) + ulong(r)] = acc;
}

#endif /* CINDER_ENGINE_QUANT_FP8_METAL */
