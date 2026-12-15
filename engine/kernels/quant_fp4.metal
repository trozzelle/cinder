/*
 * Cinder: engine/kernels/quant_fp4.metal
 *
 * Native zero-copy FP4 E2M1 (WeightFormat::Fp4) Metal 3.1 MSL kernels for both
 * ModelOpt / Hugging Face NVFP4 (block-16 F8E4M3 * optional F32 weight_scale_2)
 * and OCP MXFP4 (block-32 U8 E8M0):
 *   - Plane 0: W      (device const uchar *) RowMajor packed nibbles [R, K / 2]
 *                     (low nibble = even col, high nibble = odd col)
 *   - Plane 1: scales (device const uchar *) Tiled2D(1, 16|32) block scales
 *                     [R, K / 16] F8E4M3 (NVFP4) or [R, K / 32] U8 E8M0 (MXFP4)
 *   - Plane 2 (optional, NVFP4): g_scale (device const float *) scalar [1] or [E]
 *
 * When CINDER_METAL4_COMPANION is defined by metal4_ops.metal, only the shared
 * decoders and fp4_load_b_tile tile loader are exposed for metal4_quant_fp4.metal.
 */
#ifndef CINDER_ENGINE_QUANT_FP4_METAL
#define CINDER_ENGINE_QUANT_FP4_METAL

/* Exact 16-entry OCP/NV FP4 E2M1 lookup table (sign bit 3, 2-bit exp bias 1, 1-bit mantissa). */
constant float kFp4E2M1Lut[16] = {
	 0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
	-0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float fp4_e2m1_decode(uint nibble)
{
	return kFp4E2M1Lut[nibble & 0x0Fu];
}

inline float fp4_e8m0_to_f32(uchar e)
{
	return e8m0_to_f32(e);
}

/* Exact OCP FP8 E4M3FN -> FP32 scalar decoder (bias 7, max +/-448.0, 0x7F/0xFF NaN). */
inline float fp4_f8e4m3_to_f32(uchar b)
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

/* -------------------------------------------------------------------------- */
/* Cooperative [64 x 32] FP4 weight tile loader (matrix-core GEMM B operand)  */
/*                                                                            */
/* 128 threads fill sh_B[64][LD]: thread tid owns row n = tid >> 1 and the    */
/* 16 k-elements [k0 + 16 * (tid & 1), +16) = 8 packed bytes. Because K is    */
/* always a multiple of 16 (NVFP4) or 32 (MXFP4), all 16 elements owned by a  */
/* thread share one block scale and are either wholly in-bounds or wholly     */
/* out-of-bounds (even when K % 32 == 16 for NVFP4). Shared by Metal 3.1      */
/* (_mma, LD = 36) and Metal 4 (_mpp, LD = 32).                               */
/* -------------------------------------------------------------------------- */

template <typename T_TILE, uint LD>
inline void fp4_load_b_tile(threadgroup T_TILE *sh_B,
			    device const uchar *W,
			    device const uchar *scales,
			    float               gscale,
			    uint                row_first,
			    uint                n_valid,
			    uint                k0,
			    uint                K,
			    uint                w_row_bytes,
			    uint                s_row_bytes,
			    uint                is_mxfp4,
			    uint                tid)
{
	const uint n  = tid >> 1;
	const uint h  = tid & 1u;
	const uint kb = k0 + h * 16u;
	threadgroup T_TILE *dst = sh_B + n * LD + h * 16u;
	if (n < n_valid && kb < K) {
		const uint row = row_first + n;
		device const uchar *wb = W + ulong(row) * ulong(w_row_bytes) + ulong(kb >> 1);
		const uint blk = (is_mxfp4 != 0u) ? (kb >> 5) : (kb >> 4);
		const uchar sb = scales[ulong(row) * ulong(s_row_bytes) + ulong(blk)];
		const float sc = (is_mxfp4 != 0u) ? fp4_e8m0_to_f32(sb)
						  : (fp4_f8e4m3_to_f32(sb) * gscale);
		#pragma unroll
		for (uint j = 0u; j < 8u; j++) {
			const uchar byte = wb[j];
			dst[2u * j + 0u] = T_TILE(fp4_e2m1_decode(byte & 0x0Fu) * sc);
			dst[2u * j + 1u] = T_TILE(fp4_e2m1_decode(byte >> 4) * sc);
		}
	} else {
		#pragma unroll
		for (uint t = 0u; t < 16u; t++)
			dst[t] = T_TILE(0.0f);
	}
}

#ifndef CINDER_METAL4_COMPANION

/* -------------------------------------------------------------------------- */
/* 0. embed_lookup_fp4: zero-copy 2-4 plane FP4 embedding lookup              */
/*    Grid: (ceil(d_model / 256), n_tokens, 1) TGs, 256 threads               */
/* -------------------------------------------------------------------------- */

kernel void embed_lookup_fp4(device const uchar          *W         [[buffer(0)]],
			     device const uchar          *scales    [[buffer(1)]],
			     device const float          *g_scale   [[buffer(2)]],
			     device const int            *token_ids [[buffer(3)]],
			     device float                *out       [[buffer(4)]],
			     constant MetalFp4EmbedParams &p        [[buffer(5)]],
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
	const uint tok     = uint(raw_tok);
	const uchar packed = W[ulong(tok) * ulong(p.w_row_bytes) + ulong(col >> 1)];
	const uint nib     = ((col & 1u) == 0u) ? (packed & 0x0Fu) : (packed >> 4);
	const uint blk     = (p.is_mxfp4 != 0u) ? (col >> 5) : (col >> 4);
	const uchar sb     = scales[ulong(tok) * ulong(p.s_row_bytes) + ulong(blk)];
	const float sc     = (p.is_mxfp4 != 0u)
			     ? e8m0_to_f32(sb)
			     : (fp4_f8e4m3_to_f32(sb) * ((p.has_global_scale != 0u) ? g_scale[0] : 1.0f));
	out[ulong(t) * ulong(p.d_model) + ulong(col)] = fp4_e2m1_decode(nib) * sc;
}

/* -------------------------------------------------------------------------- */
/* Vectorized simdgroup dot-product primitives (32 lanes -> scalar sum)       */
/* -------------------------------------------------------------------------- */

template <bool IS_MXFP4>
inline float dot_fp4_simd_impl(device const float *x,
			       device const uchar *w_row,
			       device const uchar *s_row,
			       float               gscale,
			       uint                K,
			       uint                lane)
{
	/* Each packed_uchar4 carries 8 E2M1 weights: 1/2 NVFP4 block or 1/4 MXFP4 block. */
	const uint n_words = K >> 3;
	device const packed_uchar4 *w4 = (device const packed_uchar4 *)w_row;
	float sum = 0.0f;
	for (uint wi = lane; wi < n_words; wi += 32u) {
		const uchar4 qb = uchar4(w4[wi]);
		const uint k = wi << 3;
		float bsum = 0.0f;
		bsum = fma(x[k + 0u], fp4_e2m1_decode(qb.x & 0x0Fu), bsum);
		bsum = fma(x[k + 1u], fp4_e2m1_decode(qb.x >> 4),    bsum);
		bsum = fma(x[k + 2u], fp4_e2m1_decode(qb.y & 0x0Fu), bsum);
		bsum = fma(x[k + 3u], fp4_e2m1_decode(qb.y >> 4),    bsum);
		bsum = fma(x[k + 4u], fp4_e2m1_decode(qb.z & 0x0Fu), bsum);
		bsum = fma(x[k + 5u], fp4_e2m1_decode(qb.z >> 4),    bsum);
		bsum = fma(x[k + 6u], fp4_e2m1_decode(qb.w & 0x0Fu), bsum);
		bsum = fma(x[k + 7u], fp4_e2m1_decode(qb.w >> 4),    bsum);
		const float sc = IS_MXFP4
				 ? fp4_e8m0_to_f32(s_row[wi >> 2])
				 : (fp4_f8e4m3_to_f32(s_row[wi >> 1]) * gscale);
		sum = fma(sc, bsum, sum);
	}
	return simd_sum(sum);
}

inline float dot_fp4_simd(device const float *x,
			  device const uchar *w_row,
			  device const uchar *s_row,
			  float               gscale,
			  uint                K,
			  uint                is_mxfp4,
			  uint                lane)
{
	if (is_mxfp4 != 0u)
		return dot_fp4_simd_impl<true>(x, w_row, s_row, 1.0f, K, lane);
	return dot_fp4_simd_impl<false>(x, w_row, s_row, gscale, K, lane);
}

template <bool IS_MXFP4>
inline void dot_fp4_4tok_impl(device const float *x0,
			      device const float *x1,
			      device const float *x2,
			      device const float *x3,
			      device const uchar *w_row,
			      device const uchar *s_row,
			      float               gscale,
			      uint                K,
			      uint                lane,
			      thread float       &s0,
			      thread float       &s1,
			      thread float       &s2,
			      thread float       &s3)
{
	const uint n_words = K >> 3;
	device const packed_uchar4 *w4 = (device const packed_uchar4 *)w_row;
	s0 = 0.0f;
	s1 = 0.0f;
	s2 = 0.0f;
	s3 = 0.0f;
	for (uint wi = lane; wi < n_words; wi += 32u) {
		const uchar4 qb = uchar4(w4[wi]);
		const float w0 = fp4_e2m1_decode(qb.x & 0x0Fu);
		const float w1 = fp4_e2m1_decode(qb.x >> 4);
		const float w2 = fp4_e2m1_decode(qb.y & 0x0Fu);
		const float w3 = fp4_e2m1_decode(qb.y >> 4);
		const float w4v = fp4_e2m1_decode(qb.z & 0x0Fu);
		const float w5 = fp4_e2m1_decode(qb.z >> 4);
		const float w6 = fp4_e2m1_decode(qb.w & 0x0Fu);
		const float w7 = fp4_e2m1_decode(qb.w >> 4);
		const uint k = wi << 3;

		float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
		b0 = fma(x0[k + 0u], w0,  b0); b1 = fma(x1[k + 0u], w0,  b1);
		b2 = fma(x2[k + 0u], w0,  b2); b3 = fma(x3[k + 0u], w0,  b3);
		b0 = fma(x0[k + 1u], w1,  b0); b1 = fma(x1[k + 1u], w1,  b1);
		b2 = fma(x2[k + 1u], w1,  b2); b3 = fma(x3[k + 1u], w1,  b3);
		b0 = fma(x0[k + 2u], w2,  b0); b1 = fma(x1[k + 2u], w2,  b1);
		b2 = fma(x2[k + 2u], w2,  b2); b3 = fma(x3[k + 2u], w2,  b3);
		b0 = fma(x0[k + 3u], w3,  b0); b1 = fma(x1[k + 3u], w3,  b1);
		b2 = fma(x2[k + 3u], w3,  b2); b3 = fma(x3[k + 3u], w3,  b3);
		b0 = fma(x0[k + 4u], w4v, b0); b1 = fma(x1[k + 4u], w4v, b1);
		b2 = fma(x2[k + 4u], w4v, b2); b3 = fma(x3[k + 4u], w4v, b3);
		b0 = fma(x0[k + 5u], w5,  b0); b1 = fma(x1[k + 5u], w5,  b1);
		b2 = fma(x2[k + 5u], w5,  b2); b3 = fma(x3[k + 5u], w5,  b3);
		b0 = fma(x0[k + 6u], w6,  b0); b1 = fma(x1[k + 6u], w6,  b1);
		b2 = fma(x2[k + 6u], w6,  b2); b3 = fma(x3[k + 6u], w6,  b3);
		b0 = fma(x0[k + 7u], w7,  b0); b1 = fma(x1[k + 7u], w7,  b1);
		b2 = fma(x2[k + 7u], w7,  b2); b3 = fma(x3[k + 7u], w7,  b3);

		const float sc = IS_MXFP4
				 ? fp4_e8m0_to_f32(s_row[wi >> 2])
				 : (fp4_f8e4m3_to_f32(s_row[wi >> 1]) * gscale);
		s0 = fma(sc, b0, s0);
		s1 = fma(sc, b1, s1);
		s2 = fma(sc, b2, s2);
		s3 = fma(sc, b3, s3);
	}
	s0 = simd_sum(s0);
	s1 = simd_sum(s1);
	s2 = simd_sum(s2);
	s3 = simd_sum(s3);
}

/* -------------------------------------------------------------------------- */
/* 1. matmul_fp4_gemv: decode (n_tokens == 1), 1 simdgroup per output row     */
/*    Grid: (ceil(R / 4), 1, 1) TGs, 128 threads (4 simdgroups)               */
/* -------------------------------------------------------------------------- */

kernel void matmul_fp4_gemv(device const float            *X       [[buffer(0)]],
			    device const uchar            *W       [[buffer(1)]],
			    device const uchar            *scales  [[buffer(2)]],
			    device const float            *g_scale [[buffer(3)]],
			    device const float            *bias    [[buffer(4)]],
			    device float                  *Y       [[buffer(5)]],
			    constant MetalFp4MatmulParams &p       [[buffer(6)]],
			    uint tgid                              [[threadgroup_position_in_grid]],
			    uint sg                                [[simdgroup_index_in_threadgroup]],
			    uint lane                              [[thread_index_in_simdgroup]],
			    uint n_sg                              [[simdgroups_per_threadgroup]])
{
	const uint r = tgid * n_sg + sg;
	if (r >= p.R)
		return;

	const float gs = (p.has_global_scale != 0u) ? g_scale[0] : 1.0f;
	device const uchar *w_row = W + ulong(r) * ulong(p.w_row_bytes);
	device const uchar *s_row = scales + ulong(r) * ulong(p.s_row_bytes);
	const float s = dot_fp4_simd(X, w_row, s_row, gs, p.K, p.is_mxfp4, lane);
	if (lane == 0u) {
		const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
		Y[r] = s + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. matmul_fp4_gemm: scalar prefill (n_tokens > 1), 4-token tiled           */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1) TGs, 128 threads             */
/* -------------------------------------------------------------------------- */

kernel void matmul_fp4_gemm(device const float            *X       [[buffer(0)]],
			    device const uchar            *W       [[buffer(1)]],
			    device const uchar            *scales  [[buffer(2)]],
			    device const float            *g_scale [[buffer(3)]],
			    device const float            *bias    [[buffer(4)]],
			    device float                  *Y       [[buffer(5)]],
			    constant MetalFp4MatmulParams &p       [[buffer(6)]],
			    uint2 tgid                             [[threadgroup_position_in_grid]],
			    uint  sg                               [[simdgroup_index_in_threadgroup]],
			    uint  lane                             [[thread_index_in_simdgroup]],
			    uint  n_sg                             [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;

	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const float gs = (p.has_global_scale != 0u) ? g_scale[0] : 1.0f;
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	device const uchar *w_row = W + ulong(r) * ulong(p.w_row_bytes);
	device const uchar *s_row = scales + ulong(r) * ulong(p.s_row_bytes);

	if (nt == 1u) {
		device const float *xt = X + ulong(t0) * ulong(p.K);
		const float s = dot_fp4_simd(xt, w_row, s_row, gs, p.K, p.is_mxfp4, lane);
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
	if (p.is_mxfp4 != 0u) {
		dot_fp4_4tok_impl<true>(x0, x1, x2, x3, w_row, s_row, 1.0f, p.K, lane,
					s0, s1, s2, s3);
	} else {
		dot_fp4_4tok_impl<false>(x0, x1, x2, x3, w_row, s_row, gs, p.K, lane,
					 s0, s1, s2, s3);
	}
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 3. moe_gate_up_swiglu_fp4: separate or fused FP4 MoE gate+up+SwiGLU        */
/*    Grid: (ceil(R / 4), n_tokens * top_k, 1) TGs, 128 threads               */
/* -------------------------------------------------------------------------- */

kernel void moe_gate_up_swiglu_fp4(device const float        *X          [[buffer(0)]],
				   device const uchar        *gate_w     [[buffer(1)]],
				   device const uchar        *gate_s     [[buffer(2)]],
				   device const float        *gate_gs    [[buffer(3)]],
				   device const uchar        *up_w       [[buffer(4)]],
				   device const uchar        *up_s       [[buffer(5)]],
				   device const float        *up_gs      [[buffer(6)]],
				   device const int          *expert_ids [[buffer(7)]],
				   device float              *moe_act    [[buffer(8)]],
				   constant MetalFp4MoeParams &p         [[buffer(9)]],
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
	device const uchar *g_wrow = gate_w + ulong(le) * p.g_w_stride + ulong(r)  * ulong(p.g_w_row_bytes);
	device const uchar *g_srow = gate_s + ulong(le) * p.g_s_stride + ulong(r)  * ulong(p.g_s_row_bytes);
	device const uchar *u_wrow = up_w   + ulong(le) * p.u_w_stride + ulong(ur) * ulong(p.u_w_row_bytes);
	device const uchar *u_srow = up_s   + ulong(le) * p.u_s_stride + ulong(ur) * ulong(p.u_s_row_bytes);
	const float g_gs = (p.g_has_global_scale != 0u)
			   ? gate_gs[ulong(le) * ulong(p.g_gscale_stride_elems)]
			   : 1.0f;
	const float u_gs = (p.u_has_global_scale != 0u)
			   ? up_gs[ulong(le) * ulong(p.u_gscale_stride_elems)]
			   : 1.0f;

	const float g = dot_fp4_simd(xt, g_wrow, g_srow, g_gs, p.K, p.g_is_mxfp4, lane);
	const float u = dot_fp4_simd(xt, u_wrow, u_srow, u_gs, p.K, p.u_is_mxfp4, lane);
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.R) + ulong(r)] = silu_f32(g) * u;
}

/* -------------------------------------------------------------------------- */
/* 4. moe_down_weighted_reduce_fp4: FP4 MoE down projection + weighted sum    */
/*    Grid: (ceil(R / 4), n_tokens, 1) TGs, 128 threads                       */
/* -------------------------------------------------------------------------- */

kernel void moe_down_weighted_reduce_fp4(device const float        *moe_act        [[buffer(0)]],
					 device const uchar        *down_w         [[buffer(1)]],
					 device const uchar        *down_s         [[buffer(2)]],
					 device const float        *down_gs        [[buffer(3)]],
					 device const int          *expert_ids     [[buffer(4)]],
					 device const float        *expert_weights [[buffer(5)]],
					 device float              *out            [[buffer(6)]],
					 constant MetalFp4MoeParams &p             [[buffer(7)]],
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
		device const uchar *d_wrow = down_w + ulong(le) * p.g_w_stride + ulong(r) * ulong(p.g_w_row_bytes);
		device const uchar *d_srow = down_s + ulong(le) * p.g_s_stride + ulong(r) * ulong(p.g_s_row_bytes);
		const float d_gs = (p.g_has_global_scale != 0u)
				   ? down_gs[ulong(le) * ulong(p.g_gscale_stride_elems)]
				   : 1.0f;
		const float dv = dot_fp4_simd(act, d_wrow, d_srow, d_gs, p.K, p.g_is_mxfp4, lane);
		acc = fma(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[ulong(t) * ulong(p.R) + ulong(r)] = acc;
}

/* -------------------------------------------------------------------------- */
/* 5. Metal 3.1 simdgroup_matrix GEMM: matmul_fp4_mma                         */
/*    Grid: (ceil(R / 64), ceil(n_tokens / 32), 1) TGs, 128 threads           */
/* -------------------------------------------------------------------------- */

inline void matmul_fp4_mma_impl(device const float            *X,
				device const uchar            *W,
				device const uchar            *scales,
				device const float            *g_scale,
				device const float            *bias,
				device float                  *Y,
				constant MetalFp4MatmulParams &p,
				threadgroup float             *sh_C,
				uint2                          tgid,
				uint                           tid,
				uint                           sg)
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
	const float gs     = (p.has_global_scale != 0u) ? g_scale[0] : 1.0f;

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, X, m0, k0, p.n_tokens, p.K, tid);
		fp4_load_b_tile<half, MMA_LD>(sh_B, W, scales, gs, n0, n_valid, k0, p.K,
					      p.w_row_bytes, p.s_row_bytes, p.is_mxfp4, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, Y, bias, p.has_bias, acc, m0, n0, p.n_tokens, p.R,
				 sg_m, sg_n, tid);
}

kernel void matmul_fp4_mma(device const float            *X       [[buffer(0)]],
			   device const uchar            *W       [[buffer(1)]],
			   device const uchar            *scales  [[buffer(2)]],
			   device const float            *g_scale [[buffer(3)]],
			   device const float            *bias    [[buffer(4)]],
			   device float                  *Y       [[buffer(5)]],
			   constant MetalFp4MatmulParams &p       [[buffer(6)]],
			   uint2 tgid                             [[threadgroup_position_in_grid]],
			   uint  tid                              [[thread_index_in_threadgroup]],
			   uint  sg                               [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_mem[MMA_SMEM_FLOATS];
	matmul_fp4_mma_impl(X, W, scales, g_scale, bias, Y, p, sh_mem, tgid, tid, sg);
}

/* -------------------------------------------------------------------------- */
/* 6. Token-grouped FP4 MoE GEMMs (indirect dispatch, <= 32 rows / TG):       */
/*    moe_grouped_gate_up_swiglu_fp4_mma  Grid: (ceil(d_ff_exp / 64), tiles)  */
/*    moe_grouped_down_fp4_mma            Grid: (ceil(d_model  / 64), tiles)  */
/* -------------------------------------------------------------------------- */

inline void moe_grouped_gate_up_fp4_mma_impl(device const float                *sorted_x,
					     device const uchar                *gate_w,
					     device const uchar                *gate_s,
					     device const float                *gate_gs,
					     device const uchar                *up_w,
					     device const uchar                *up_s,
					     device const float                *up_gs,
					     device const MetalMoeTileDesc     *tile_map,
					     device float                      *sorted_act,
					     constant MetalMoeGroupedFp4Params &p,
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
	const float g_gs = (p.g_has_global_scale != 0u)
			   ? gate_gs[ulong(td.local_exp) * ulong(p.g_gscale_stride_elems)]
			   : 1.0f;
	const float u_gs = (p.u_has_global_scale != 0u)
			   ? up_gs[ulong(td.local_exp) * ulong(p.u_gscale_stride_elems)]
			   : 1.0f;

	simdgroup_float8x8 acc_g[2][4];
	simdgroup_float8x8 acc_u[2][4];
	metal_mma_zero_acc(acc_g);
	metal_mma_zero_acc(acc_u);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		fp4_load_b_tile<half, MMA_LD>(sh_Bg, Gw, Gs, g_gs, n0, n_valid, k0, p.K,
					      p.g_w_row_bytes, p.g_s_row_bytes, p.g_is_mxfp4, tid);
		fp4_load_b_tile<half, MMA_LD>(sh_Bu, Uw, Us, u_gs, ur0, n_valid, k0, p.K,
					      p.u_w_row_bytes, p.u_s_row_bytes, p.u_is_mxfp4, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep2<half>(sh_A, sh_Bg, sh_Bu, acc_g, acc_u, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_swiglu_store(sh_mem, sorted_act + ulong(td.m_start) * ulong(p.R),
					acc_g, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

kernel void moe_grouped_gate_up_swiglu_fp4_mma(
		device const float                 *sorted_x   [[buffer(0)]],
		device const uchar                 *gate_w     [[buffer(1)]],
		device const uchar                 *gate_s     [[buffer(2)]],
		device const float                 *gate_gs    [[buffer(3)]],
		device const uchar                 *up_w       [[buffer(4)]],
		device const uchar                 *up_s       [[buffer(5)]],
		device const float                 *up_gs      [[buffer(6)]],
		device const MetalMoeTileDesc      *tile_map   [[buffer(7)]],
		device float                       *sorted_act [[buffer(8)]],
		constant MetalMoeGroupedFp4Params  &p          [[buffer(9)]],
		uint2 tgid                                      [[threadgroup_position_in_grid]],
		uint  tid                                       [[thread_index_in_threadgroup]],
		uint  sg                                        [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_mem[MMA_SMEM_GATE_UP_FLOATS];
	moe_grouped_gate_up_fp4_mma_impl(sorted_x, gate_w, gate_s, gate_gs,
					 up_w, up_s, up_gs, tile_map,
					 sorted_act, p, sh_mem, tgid, tid, sg);
}

inline void moe_grouped_down_fp4_mma_impl(device const float                *sorted_act,
					  device const uchar                *down_w,
					  device const uchar                *down_s,
					  device const float                *down_gs,
					  device const MetalMoeTileDesc     *tile_map,
					  device float                      *sorted_out,
					  constant MetalMoeGroupedFp4Params &p,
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
	const float d_gs = (p.g_has_global_scale != 0u)
			   ? down_gs[ulong(td.local_exp) * ulong(p.g_gscale_stride_elems)]
			   : 1.0f;

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		fp4_load_b_tile<half, MMA_LD>(sh_B, Dw, Ds, d_gs, n0, n_valid, k0, p.K,
					      p.g_w_row_bytes, p.g_s_row_bytes, p.g_is_mxfp4, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, sorted_out + ulong(td.m_start) * ulong(p.R), sorted_out, 0u,
				 acc, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

kernel void moe_grouped_down_fp4_mma(
		device const float                 *sorted_act [[buffer(0)]],
		device const uchar                 *down_w     [[buffer(1)]],
		device const uchar                 *down_s     [[buffer(2)]],
		device const float                 *down_gs    [[buffer(3)]],
		device const MetalMoeTileDesc      *tile_map   [[buffer(4)]],
		device float                       *sorted_out [[buffer(5)]],
		constant MetalMoeGroupedFp4Params  &p          [[buffer(6)]],
		uint2 tgid                                      [[threadgroup_position_in_grid]],
		uint  tid                                       [[thread_index_in_threadgroup]],
		uint  sg                                        [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_mem[MMA_SMEM_FLOATS];
	moe_grouped_down_fp4_mma_impl(sorted_act, down_w, down_s, down_gs, tile_map,
				      sorted_out, p, sh_mem, tgid, tid, sg);
}

/* -------------------------------------------------------------------------- */
/* Sparse-block exact GEMV for HeadScreen exact verification                  */
/*   Grid: (grid_blocks * 32, n_tokens, 1), TG: (128, 1, 1)                   */
/* -------------------------------------------------------------------------- */

kernel void matmul_fp4_blocks(device const float          *X            [[buffer(0)]],
			      device const uchar          *W            [[buffer(1)]],
			      device const uchar          *scales       [[buffer(2)]],
			      device const float          *global_scale [[buffer(3)]],
			      device float                *Y            [[buffer(4)]],
			      device const uchar          *block_flags  [[buffer(5)]],
			      device const uint           *block_ids    [[buffer(6)]],
			      device const uint           *block_counts [[buffer(7)]],
			      constant MatmulBlocksParams &p            [[buffer(8)]],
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

	const uint          is_mx  = (p.flags & 1u) != 0u ? 1u : 0u;
	const float         gscale = ((p.flags & 2u) != 0u) ? global_scale[0] : 1.0f;
	device const float *xt     = X + ulong(t) * ulong(p.K);
	device const uchar *w_row  = W + ulong(r) * ulong(p.w_row_bytes);
	device const uchar *s_row  = scales + ulong(r) * ulong(p.s_row_bytes);
	const float         dot    = dot_fp4_simd(xt, w_row, s_row, gscale, p.K, is_mx, lane);
	if (lane == 0u)
		Y[out_idx] = dot;
}

#endif /* CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_FP4_METAL */
