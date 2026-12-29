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
/* Cooperative [64 x 32] FP8 weight tile loader (matrix-core GEMM B operand)   */
/*                                                                            */
/* 128 threads fill sh_B[64][LD]: thread t owns weight row n = t >> 1 (logical */
/* row row_first + n of the matrix / expert slab at W) and the 16 k-elements   */
/* [16 * (t & 1), +16) of the BK = 32 step starting at k0. Each element is     */
/* fp8_e4m3fn_to_f32(w) * scale with the scale resolved per element for every  */
/* layout: InputVec (scalar), OutputVec (per row) and Tiled2D with arbitrary   */
/* tile_r / tile_k / tile_row_phase (the (row, k-block) scale is re-read only  */
/* when k crosses a tile_k boundary). Rows >= n_valid and k >= K (odd K tails) */
/* are zero filled. Shared by the Metal 3.1 (_mma, LD = 36) and Metal 4        */
/* (_mpp, LD = 32) kernels; the Metal 4 companion library defines              */
/* CINDER_METAL4_COMPANION so only this loader is pulled in.                   */
/* -------------------------------------------------------------------------- */

template <typename T_TILE, uint LD>
inline void fp8_load_b_tile(threadgroup T_TILE *sh_B,
			    device const uchar *W,
			    device const uchar *scales,
			    uint                row_first,
			    uint                n_valid,
			    uint                k0,
			    uint                K,
			    uint                scale_dtype,
			    uint                scale_layout,
			    uint                tile_r,
			    uint                tile_k,
			    uint                scale_row_elems,
			    uint                tile_row_phase,
			    uint                tid)
{
	const uint n  = tid >> 1;
	const uint h  = tid & 1u;
	const uint kb = k0 + h * 16u;
	float v[16];
	if (n < n_valid && kb < K) {
		const uint row = row_first + n;
		device const uchar *wr = W + ulong(row) * ulong(K);
		const bool tiled = (scale_layout == FP8_SCALE_TILED_2D);
		uint kblk    = tiled ? (kb / tile_k) : 0u;
		uint blk_end = tiled ? ((kblk + 1u) * tile_k) : 0xFFFFFFFFu;
		float sc = fp8_load_scale(scales, scale_dtype, scale_layout, row, kblk,
					  scale_row_elems, tile_r, tile_row_phase);
		#pragma unroll
		for (uint t = 0u; t < 16u; t++) {
			const uint k = kb + t;
			float val = 0.0f;
			if (k < K) {
				if (k >= blk_end) {
					kblk++;
					blk_end += tile_k;
					sc = fp8_load_scale(scales, scale_dtype, scale_layout, row, kblk,
							    scale_row_elems, tile_r, tile_row_phase);
				}
				val = fp8_e4m3fn_to_f32(wr[k]) * sc;
			}
			v[t] = val;
		}
	} else {
		#pragma unroll
		for (uint t = 0u; t < 16u; t++)
			v[t] = 0.0f;
	}
	threadgroup T_TILE *dst = sh_B + n * LD + h * 16u;
	#pragma unroll
	for (uint t = 0u; t < 16u; t++)
		dst[t] = T_TILE(v[t]);
}

#ifndef CINDER_METAL4_COMPANION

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

/* -------------------------------------------------------------------------- */
/* Metal 3.1 simdgroup_matrix GEMM: matmul_fp8_mma                             */
/*   Grid: (ceil(R / 64), ceil(n_tokens / 32), 1) TGs, 128 threads             */
/*   Same buffer bindings as matmul_fp8_gemm; selected for                     */
/*   n_tokens >= kWmmaMinTokens. Handles every scale layout (InputVec,         */
/*   OutputVec, Tiled2D with arbitrary tile_r / tile_k / tile_row_phase) and   */
/*   odd K tails through the shared fp8_load_b_tile.                           */
/* -------------------------------------------------------------------------- */

inline void matmul_fp8_mma_impl(device const float          *X,
				device const uchar          *W,
				device const uchar          *scales,
				device const float          *bias,
				device float                *Y,
				constant MetalFp8MatmulParams &p,
				threadgroup float           *sh_C,
				uint2                        tgid,
				uint                         tid,
				uint                         sg)
{
	const uint n0 = tgid.x * MMA_BN;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;

	threadgroup half *sh_A = (threadgroup half *)sh_C;
	threadgroup half *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, X, m0, k0, p.n_tokens, p.K, tid);
		fp8_load_b_tile<half, MMA_LD>(sh_B, W, scales, n0, n_valid, k0, p.K,
					      p.scale_dtype, p.scale_layout, p.tile_r, p.tile_k,
					      p.scale_row_elems, p.tile_row_phase, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, Y, bias, p.has_bias, acc, m0, n0, p.n_tokens, p.R,
				 sg_m, sg_n, tid);
}

kernel void matmul_fp8_mma(device const float           *X      [[buffer(0)]],
			   device const uchar           *W      [[buffer(1)]],
			   device const uchar           *scales [[buffer(2)]],
			   device const float           *bias   [[buffer(3)]],
			   device float                 *Y      [[buffer(4)]],
			   constant MetalFp8MatmulParams &p     [[buffer(5)]],
			   uint2 tgid                           [[threadgroup_position_in_grid]],
			   uint  tid                            [[thread_index_in_threadgroup]],
			   uint  sg                             [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_mem[MMA_SMEM_FLOATS];
	matmul_fp8_mma_impl(X, W, scales, bias, Y, p, sh_mem, tgid, tid, sg);
}

/* -------------------------------------------------------------------------- */
/* Token-grouped MoE GEMMs (indirect dispatch, one tile of <= 32 rows of one   */
/* local expert per threadgroup):                                              */
/*   moe_grouped_gate_up_swiglu_fp8_mma  Grid: (ceil(d_ff_exp / 64), tiles)    */
/*   moe_grouped_down_fp8_mma            Grid: (ceil(d_model  / 64), tiles)    */
/* The down weight rides in the g_* fields of MetalMoeGroupedFp8Params; expert */
/* scale tiles never carry a tile_row_phase.                                   */
/* -------------------------------------------------------------------------- */

inline void moe_grouped_gate_up_fp8_mma_impl(device const float                *sorted_x,
					     device const uchar                *gate_w,
					     device const uchar                *gate_s,
					     device const uchar                *up_w,
					     device const uchar                *up_s,
					     device const MetalMoeTileDesc     *tile_map,
					     device float                      *sorted_act,
					     constant MetalMoeGroupedFp8Params &p,
					     threadgroup float                 *sh_mem,
					     uint2                              tgid,
					     uint                               tid,
					     uint                               sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup half *sh_A  = (threadgroup half *)sh_mem;
	threadgroup half *sh_Bg = sh_A + MMA_BM * MMA_LD;
	threadgroup half *sh_Bu = sh_Bg + MMA_BN * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	const uint ur0     = (p.fused_gate_up != 0u) ? (p.R + n0) : n0;
	device const float *Xt = sorted_x + ulong(td.m_start) * ulong(p.K);
	device const uchar *Gw = gate_w + ulong(td.local_exp) * p.g_w_stride;
	device const uchar *Gs = gate_s + ulong(td.local_exp) * p.g_s_stride;
	device const uchar *Uw = up_w   + ulong(td.local_exp) * p.u_w_stride;
	device const uchar *Us = up_s   + ulong(td.local_exp) * p.u_s_stride;

	simdgroup_float8x8 acc_g[2][4];
	simdgroup_float8x8 acc_u[2][4];
	metal_mma_zero_acc(acc_g);
	metal_mma_zero_acc(acc_u);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		fp8_load_b_tile<half, MMA_LD>(sh_Bg, Gw, Gs, n0, n_valid, k0, p.K,
					      p.g_scale_dtype, p.g_scale_layout, p.g_tile_r, p.g_tile_k,
					      p.g_scale_row_elems, 0u, tid);
		fp8_load_b_tile<half, MMA_LD>(sh_Bu, Uw, Us, ur0, n_valid, k0, p.K,
					      p.u_scale_dtype, p.u_scale_layout, p.u_tile_r, p.u_tile_k,
					      p.u_scale_row_elems, 0u, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep2<half>(sh_A, sh_Bg, sh_Bu, acc_g, acc_u, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_swiglu_store(sh_mem, sorted_act + ulong(td.m_start) * ulong(p.R),
					acc_g, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

kernel void moe_grouped_gate_up_swiglu_fp8_mma(
		device const float                 *sorted_x   [[buffer(0)]],
		device const uchar                 *gate_w     [[buffer(1)]],
		device const uchar                 *gate_s     [[buffer(2)]],
		device const uchar                 *up_w       [[buffer(3)]],
		device const uchar                 *up_s       [[buffer(4)]],
		device const MetalMoeTileDesc      *tile_map   [[buffer(5)]],
		device float                       *sorted_act [[buffer(6)]],
		constant MetalMoeGroupedFp8Params  &p          [[buffer(7)]],
		uint2 tgid                                      [[threadgroup_position_in_grid]],
		uint  tid                                       [[thread_index_in_threadgroup]],
		uint  sg                                        [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_mem[MMA_SMEM_GATE_UP_FLOATS];
	moe_grouped_gate_up_fp8_mma_impl(sorted_x, gate_w, gate_s, up_w, up_s, tile_map,
					 sorted_act, p, sh_mem, tgid, tid, sg);
}

inline void moe_grouped_down_fp8_mma_impl(device const float                *sorted_act,
					  device const uchar                *down_w,
					  device const uchar                *down_s,
					  device const MetalMoeTileDesc     *tile_map,
					  device float                      *sorted_out,
					  constant MetalMoeGroupedFp8Params &p,
					  threadgroup float                 *sh_C,
					  uint2                              tgid,
					  uint                               tid,
					  uint                               sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup half *sh_A = (threadgroup half *)sh_C;
	threadgroup half *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *Xt = sorted_act + ulong(td.m_start) * ulong(p.K);
	device const uchar *Dw = down_w + ulong(td.local_exp) * p.g_w_stride;
	device const uchar *Ds = down_s + ulong(td.local_exp) * p.g_s_stride;

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		fp8_load_b_tile<half, MMA_LD>(sh_B, Dw, Ds, n0, n_valid, k0, p.K,
					      p.g_scale_dtype, p.g_scale_layout, p.g_tile_r, p.g_tile_k,
					      p.g_scale_row_elems, 0u, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, sorted_out + ulong(td.m_start) * ulong(p.R), sorted_out, 0u,
				 acc, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

kernel void moe_grouped_down_fp8_mma(
		device const float                 *sorted_act [[buffer(0)]],
		device const uchar                 *down_w     [[buffer(1)]],
		device const uchar                 *down_s     [[buffer(2)]],
		device const MetalMoeTileDesc      *tile_map   [[buffer(3)]],
		device float                       *sorted_out [[buffer(4)]],
		constant MetalMoeGroupedFp8Params  &p          [[buffer(5)]],
		uint2 tgid                                      [[threadgroup_position_in_grid]],
		uint  tid                                       [[thread_index_in_threadgroup]],
		uint  sg                                        [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_mem[MMA_SMEM_FLOATS];
	moe_grouped_down_fp8_mma_impl(sorted_act, down_w, down_s, tile_map, sorted_out, p, sh_mem,
				      tgid, tid, sg);
}

/* -------------------------------------------------------------------------- */
/* Sparse-block exact GEMV for HeadScreen exact verification                  */
/*   Grid: (grid_blocks * 32, n_tokens, 1), TG: (128, 1, 1)                   */
/* -------------------------------------------------------------------------- */

kernel void matmul_fp8_blocks(device const float          *X            [[buffer(0)]],
			      device const uchar          *W            [[buffer(1)]],
			      device const uchar          *scales       [[buffer(2)]],
			      device float                *Y            [[buffer(3)]],
			      device const uchar          *block_flags  [[buffer(4)]],
			      device const uint           *block_ids    [[buffer(5)]],
			      device const uint           *block_counts [[buffer(6)]],
			      constant MatmulBlocksParams &p            [[buffer(7)]],
			      uint2 tgid [[threadgroup_position_in_grid]],
			      uint  sg   [[simdgroup_index_in_threadgroup]],
			      uint  lane [[thread_index_in_simdgroup]])
{
	const uint slot       = tgid.x >> 5;
	const uint sub        = tgid.x & 31u;
	const uint t          = tgid.y;
	const uint row_in_blk = (sub << 2) + sg;
	if (t >= p.n_tokens)
		return;

	uint  blk     = slot;
	ulong out_idx = 0ul;
	if (p.use_ids != 0u) {
		if (slot >= p.max_hot_blocks)
			return;
		out_idx = ulong(t) * ulong(p.y_stride_floats) +
			  ulong(slot) * 128ul + ulong(row_in_blk);
		if (slot >= block_counts[t]) {
			if (lane == 0u)
				Y[out_idx] = -INFINITY;
			return;
		}
		blk = block_ids[ulong(t) * ulong(p.max_hot_blocks) + slot];
	} else {
		if (slot >= p.n_blocks)
			return;
		if (block_flags[ulong(t) * ulong(p.n_blocks) + slot] == 0u)
			return;
		out_idx = ulong(t) * ulong(p.y_stride_floats) +
			  (ulong(blk) << 7) + ulong(row_in_blk);
	}

	const uint r = (blk << 7) + row_in_blk;
	if (r >= p.R) {
		if (p.use_ids != 0u && lane == 0u)
			Y[out_idx] = -INFINITY;
		return;
	}

	device const float *xt        = X + ulong(t) * ulong(p.K);
	const ulong         w_row_off = ulong(r) * ulong(p.w_row_bytes);
	const float         dot       = dot_fp8_simd(xt, W, w_row_off, scales, r, p.K,
						     p.scale_dtype, p.scale_layout,
						     p.tile_r, p.tile_k, p.scale_row_elems,
						     p.tile_row_phase, lane);
	if (lane == 0u)
		Y[out_idx] = dot;
}

#endif /* CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_FP8_METAL */
