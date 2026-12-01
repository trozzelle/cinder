/*
 * Cinder: engine/kernels/quant_mlx.metal
 *
 * Native zero-copy 3-plane MLX Affine Metal 4 MSL kernels:
 *   - Plane 0: W_u32  (device const uint *)  packed 4-bit or 8-bit weights
 *   - Plane 1: scales (device const uchar *) native F32 / F16 / BF16 per-group scales
 *   - Plane 2: biases (device const uchar *) native F32 / F16 / BF16 per-group biases
 *
 * Supports independent scale_dtype and bias_dtype across Q4/Q8 and group sizes 32/64/128.
 */
#ifndef CINDER_ENGINE_QUANT_MLX_METAL
#define CINDER_ENGINE_QUANT_MLX_METAL

/* -------------------------------------------------------------------------- */
/* Vectorized simdgroup dot-product primitives (32 lanes -> scalar sum)       */
/* -------------------------------------------------------------------------- */

template <uint G>
inline float dot_mlx_3plane_q4_simd(device const float *x,
				    device const uint  *w_row,
				    device const uchar *s_row,
				    device const uchar *b_row,
				    uint scale_dtype,
				    uint bias_dtype,
				    uint K,
				    uint lane)
{
	const uint nb             = K / G;
	const uint words_per_grp  = G >> 3;
	const uint elems_per_lane = G >> 5;
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		const float sc = read_plane_scalar_f32(s_row, scale_dtype, ulong(b));
		const float bi = read_plane_scalar_f32(b_row, bias_dtype,  ulong(b));
		device const uint  *wg = w_row + ulong(b) * ulong(words_per_grp);
		device const float *xb = x + ulong(b) * ulong(G);

		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint e = 0u; e < elems_per_lane; e++) {
			const uint i  = e * 32u + lane;
			const uint w  = wg[i >> 3];
			const uint q  = (w >> ((i & 7u) * 4u)) & 0xFu;
			const float xv = xb[i];
			acc_q = fma(xv, float(q), acc_q);
			acc_x += xv;
		}
		sum = fma(sc, acc_q, fma(bi, acc_x, sum));
	}
	return simd_sum(sum);
}

template <uint G>
inline float dot_mlx_3plane_q8_simd(device const float *x,
				    device const uint  *w_row,
				    device const uchar *s_row,
				    device const uchar *b_row,
				    uint scale_dtype,
				    uint bias_dtype,
				    uint K,
				    uint lane)
{
	const uint nb             = K / G;
	const uint words_per_grp  = G >> 2;
	const uint elems_per_lane = G >> 5;
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		const float sc = read_plane_scalar_f32(s_row, scale_dtype, ulong(b));
		const float bi = read_plane_scalar_f32(b_row, bias_dtype,  ulong(b));
		device const uint  *wg = w_row + ulong(b) * ulong(words_per_grp);
		device const float *xb = x + ulong(b) * ulong(G);

		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint e = 0u; e < elems_per_lane; e++) {
			const uint i  = e * 32u + lane;
			const uint w  = wg[i >> 2];
			const uint q  = (w >> ((i & 3u) * 8u)) & 0xFFu;
			const float xv = xb[i];
			acc_q = fma(xv, float(q), acc_q);
			acc_x += xv;
		}
		sum = fma(sc, acc_q, fma(bi, acc_x, sum));
	}
	return simd_sum(sum);
}

inline float dot_mlx_3plane_any(uint bits,
				uint group_size,
				device const float *x,
				device const uint  *w_row,
				device const uchar *s_row,
				device const uchar *b_row,
				uint scale_dtype,
				uint bias_dtype,
				uint K,
				uint lane)
{
	if (bits == 4u) {
		if (group_size == 32u)  return dot_mlx_3plane_q4_simd<32u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, K, lane);
		if (group_size == 64u)  return dot_mlx_3plane_q4_simd<64u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, K, lane);
		if (group_size == 128u) return dot_mlx_3plane_q4_simd<128u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, K, lane);
	} else if (bits == 8u) {
		if (group_size == 32u)  return dot_mlx_3plane_q8_simd<32u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, K, lane);
		if (group_size == 64u)  return dot_mlx_3plane_q8_simd<64u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, K, lane);
		if (group_size == 128u) return dot_mlx_3plane_q8_simd<128u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, K, lane);
	}
	return 0.0f;
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup_mlx: zero-copy 3-plane embedding lookup                    */
/*    Grid: (n_tokens, 1, 1) threadgroups, 256 threads per threadgroup        */
/* -------------------------------------------------------------------------- */

kernel void embed_lookup_mlx(device const uint      *W_u32     [[buffer(0)]],
			     device const uchar     *scales    [[buffer(1)]],
			     device const uchar     *biases    [[buffer(2)]],
			     device const int       *token_ids [[buffer(3)]],
			     device float           *out       [[buffer(4)]],
			     constant MlxEmbedParams &p        [[buffer(5)]],
			     uint tgid                         [[threadgroup_position_in_grid]],
			     uint tid                          [[thread_index_in_threadgroup]],
			     uint tg_size                      [[threads_per_threadgroup]],
			     uint sg                           [[simdgroup_index_in_threadgroup]],
			     uint lane                         [[thread_index_in_simdgroup]],
			     uint n_sg                         [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_tokens)
		return;

	const uint tok = uint(token_ids[tgid]);
	device const uint  *w_row = W_u32  + ulong(tok) * ulong(p.w_row_words);
	device const uchar *s_row = scales + ulong(tok) * ulong(p.s_row_bytes);
	device const uchar *b_row = biases + ulong(tok) * ulong(p.b_row_bytes);
	device float *dst = out + ulong(tgid) * ulong(p.d_model);
	const uint d = p.d_model;
	const uint G = p.group_size;

	if (G == 0u || (d % G) != 0u) {
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = 0.0f;
		return;
	}

	const uint nb = d / G;
	if (p.bits == 4u) {
		const uint words_per_grp = G >> 3;
		for (uint b = sg; b < nb; b += n_sg) {
			const float sc = read_plane_scalar_f32(s_row, p.scale_dtype, ulong(b));
			const float bi = read_plane_scalar_f32(b_row, p.bias_dtype,  ulong(b));
			device const uint *wg = w_row + ulong(b) * ulong(words_per_grp);
			for (uint i = lane; i < G; i += 32u) {
				const uint q = (wg[i >> 3] >> ((i & 7u) * 4u)) & 0xFu;
				dst[b * G + i] = fma(float(q), sc, bi);
			}
		}
		return;
	}

	if (p.bits == 8u) {
		const uint words_per_grp = G >> 2;
		for (uint b = sg; b < nb; b += n_sg) {
			const float sc = read_plane_scalar_f32(s_row, p.scale_dtype, ulong(b));
			const float bi = read_plane_scalar_f32(b_row, p.bias_dtype,  ulong(b));
			device const uint *wg = w_row + ulong(b) * ulong(words_per_grp);
			for (uint i = lane; i < G; i += 32u) {
				const uint q = (wg[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu;
				dst[b * G + i] = fma(float(q), sc, bi);
			}
		}
		return;
	}

	for (uint i = tid; i < d; i += tg_size)
		dst[i] = 0.0f;
}

/* -------------------------------------------------------------------------- */
/* 2. matmul_mlx_q{4,8}_g{32,64,128}: 3-plane decode (nt==1) & 4-tok prefill  */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1) TGs, 128 threads             */
/* -------------------------------------------------------------------------- */

template <uint G, bool IS_Q8>
inline void matmul_mlx_3plane_impl(device const float       *X,
				   device const uint        *W_u32,
				   device const uchar       *scales,
				   device const uchar       *biases,
				   device const float       *bias,
				   device float             *Y,
				   constant MlxMatmulParams &p,
				   uint2 tgid,
				   uint  sg,
				   uint  lane,
				   uint  n_sg)
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	device const uint  *w_row = W_u32  + ulong(r) * ulong(p.w_row_words);
	device const uchar *s_row = scales + ulong(r) * ulong(p.s_row_bytes);
	device const uchar *b_row = biases + ulong(r) * ulong(p.b_row_bytes);
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;

	if (nt == 1u) {
		device const float *xt = X + ulong(t0) * ulong(p.K);
		const float s = IS_Q8
			? dot_mlx_3plane_q8_simd<G>(xt, w_row, s_row, b_row, p.scale_dtype, p.bias_dtype, p.K, lane)
			: dot_mlx_3plane_q4_simd<G>(xt, w_row, s_row, b_row, p.scale_dtype, p.bias_dtype, p.K, lane);
		if (lane == 0u)
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = s + bv;
		return;
	}

	const ulong K64 = ulong(p.K);
	device const float *x0 = X + ulong(t0 + 0u) * K64;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K64;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K64;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K64;

	const uint nb             = p.K / G;
	const uint words_per_grp  = IS_Q8 ? (G >> 2) : (G >> 3);
	const uint elems_per_lane = G >> 5;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		const float sc = read_plane_scalar_f32(s_row, p.scale_dtype, ulong(b));
		const float bi = read_plane_scalar_f32(b_row, p.bias_dtype,  ulong(b));
		device const uint *wg = w_row + ulong(b) * ulong(words_per_grp);
		const ulong b_off = ulong(b) * ulong(G);

		if (IS_Q8) {
			for (uint e = 0u; e < elems_per_lane; e++) {
				const uint i  = e * 32u + lane;
				const uint w  = wg[i >> 2];
				const uint q  = (w >> ((i & 3u) * 8u)) & 0xFFu;
				const float wf = fma(sc, float(q), bi);
				const ulong idx = b_off + ulong(i);
				s0 = fma(x0[idx], wf, s0);
				s1 = fma(x1[idx], wf, s1);
				s2 = fma(x2[idx], wf, s2);
				s3 = fma(x3[idx], wf, s3);
			}
		} else {
			for (uint e = 0u; e < elems_per_lane; e++) {
				const uint i  = e * 32u + lane;
				const uint w  = wg[i >> 3];
				const uint q  = (w >> ((i & 7u) * 4u)) & 0xFu;
				const float wf = fma(sc, float(q), bi);
				const ulong idx = b_off + ulong(i);
				s0 = fma(x0[idx], wf, s0);
				s1 = fma(x1[idx], wf, s1);
				s2 = fma(x2[idx], wf, s2);
				s3 = fma(x3[idx], wf, s3);
			}
		}
	}

	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

#define DEFINE_MATMUL_MLX_KERNEL(NAME, G, IS_Q8)                                       \
kernel void NAME(device const float       *X      [[buffer(0)]],                       \
		 device const uint        *W_u32  [[buffer(1)]],                       \
		 device const uchar       *scales [[buffer(2)]],                       \
		 device const uchar       *biases [[buffer(3)]],                       \
		 device const float       *bias   [[buffer(4)]],                       \
		 device float             *Y      [[buffer(5)]],                       \
		 constant MlxMatmulParams &p      [[buffer(6)]],                       \
		 uint2 tgid                       [[threadgroup_position_in_grid]],    \
		 uint  sg                         [[simdgroup_index_in_threadgroup]],  \
		 uint  lane                       [[thread_index_in_simdgroup]],       \
		 uint  n_sg                       [[simdgroups_per_threadgroup]])      \
{                                                                                      \
	matmul_mlx_3plane_impl<G, IS_Q8>(X, W_u32, scales, biases, bias, Y, p,         \
					 tgid, sg, lane, n_sg);                        \
}

DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q4_g32,  32u,  false)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q4_g64,  64u,  false)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q4_g128, 128u, false)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q8_g32,  32u,  true)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q8_g64,  64u,  true)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q8_g128, 128u, true)

/* -------------------------------------------------------------------------- */
/* 3. moe_gate_up_swiglu_mlx_*: 3-plane fused or split gate+up+SwiGLU         */
/*    Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), 128 threads            */
/* -------------------------------------------------------------------------- */

template <uint G, bool IS_Q8>
inline void moe_gate_up_swiglu_mlx_impl(device const float          *X,
					device const uint           *gate_w,
					device const uchar          *gate_s,
					device const uchar          *gate_b,
					device const uint           *up_w,
					device const uchar          *up_s,
					device const uchar          *up_b,
					device const int            *expert_ids,
					device float                *moe_act,
					constant MlxMoeGateUpParams &p,
					uint2 tgid,
					uint  sg,
					uint  lane,
					uint  n_sg)
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.d_ff_exp || tk >= p.n_tokens * p.top_k)
		return;

	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	const uint ur = r + p.up_row_offset;

	device const float *xt    = X      + ulong(t) * ulong(p.d_model);
	device const uint  *grow_w = gate_w + ulong(le) * p.gate_w_exp_words + ulong(r)  * ulong(p.gate_w_row_words);
	device const uchar *grow_s = gate_s + ulong(le) * p.gate_s_exp_bytes + ulong(r)  * ulong(p.gate_s_row_bytes);
	device const uchar *grow_b = gate_b + ulong(le) * p.gate_b_exp_bytes + ulong(r)  * ulong(p.gate_b_row_bytes);
	device const uint  *urow_w = up_w   + ulong(le) * p.up_w_exp_words   + ulong(ur) * ulong(p.up_w_row_words);
	device const uchar *urow_s = up_s   + ulong(le) * p.up_s_exp_bytes   + ulong(ur) * ulong(p.up_s_row_bytes);
	device const uchar *urow_b = up_b   + ulong(le) * p.up_b_exp_bytes   + ulong(ur) * ulong(p.up_b_row_bytes);

	const float g = IS_Q8
		? dot_mlx_3plane_q8_simd<G>(xt, grow_w, grow_s, grow_b, p.gate_scale_dtype, p.gate_bias_dtype, p.d_model, lane)
		: dot_mlx_3plane_q4_simd<G>(xt, grow_w, grow_s, grow_b, p.gate_scale_dtype, p.gate_bias_dtype, p.d_model, lane);
	const float u = IS_Q8
		? dot_mlx_3plane_q8_simd<G>(xt, urow_w, urow_s, urow_b, p.up_scale_dtype,   p.up_bias_dtype,   p.d_model, lane)
		: dot_mlx_3plane_q4_simd<G>(xt, urow_w, urow_s, urow_b, p.up_scale_dtype,   p.up_bias_dtype,   p.d_model, lane);
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_MLX_KERNEL(NAME, G, IS_Q8)                                         \
kernel void NAME(device const float          *X          [[buffer(0)]],                       \
		 device const uint           *gate_w     [[buffer(1)]],                       \
		 device const uchar          *gate_s     [[buffer(2)]],                       \
		 device const uchar          *gate_b     [[buffer(3)]],                       \
		 device const uint           *up_w       [[buffer(4)]],                       \
		 device const uchar          *up_s       [[buffer(5)]],                       \
		 device const uchar          *up_b       [[buffer(6)]],                       \
		 device const int            *expert_ids [[buffer(7)]],                       \
		 device float                *moe_act    [[buffer(8)]],                       \
		 constant MlxMoeGateUpParams &p          [[buffer(9)]],                       \
		 uint2 tgid                              [[threadgroup_position_in_grid]],    \
		 uint  sg                                [[simdgroup_index_in_threadgroup]],  \
		 uint  lane                              [[thread_index_in_simdgroup]],       \
		 uint  n_sg                              [[simdgroups_per_threadgroup]])      \
{                                                                                             \
	moe_gate_up_swiglu_mlx_impl<G, IS_Q8>(X, gate_w, gate_s, gate_b, up_w, up_s, up_b,    \
					      expert_ids, moe_act, p, tgid, sg, lane, n_sg);  \
}

DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q4_g32,  32u,  false)
DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q4_g64,  64u,  false)
DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q4_g128, 128u, false)
DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q8_g32,  32u,  true)
DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q8_g64,  64u,  true)
DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q8_g128, 128u, true)

/* Fallback when split MLX gate_exps and up_exps differ in (bits, group_size) */
kernel void moe_gate_up_swiglu_mlx_generic(device const float          *X          [[buffer(0)]],
					   device const uint           *gate_w     [[buffer(1)]],
					   device const uchar          *gate_s     [[buffer(2)]],
					   device const uchar          *gate_b     [[buffer(3)]],
					   device const uint           *up_w       [[buffer(4)]],
					   device const uchar          *up_s       [[buffer(5)]],
					   device const uchar          *up_b       [[buffer(6)]],
					   device const int            *expert_ids [[buffer(7)]],
					   device float                *moe_act    [[buffer(8)]],
					   constant MlxMoeGateUpParams &p          [[buffer(9)]],
					   uint2 tgid                              [[threadgroup_position_in_grid]],
					   uint  sg                                [[simdgroup_index_in_threadgroup]],
					   uint  lane                              [[thread_index_in_simdgroup]],
					   uint  n_sg                              [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.d_ff_exp || tk >= p.n_tokens * p.top_k)
		return;

	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	const uint ur = r + p.up_row_offset;

	device const float *xt     = X      + ulong(t) * ulong(p.d_model);
	device const uint  *grow_w = gate_w + ulong(le) * p.gate_w_exp_words + ulong(r)  * ulong(p.gate_w_row_words);
	device const uchar *grow_s = gate_s + ulong(le) * p.gate_s_exp_bytes + ulong(r)  * ulong(p.gate_s_row_bytes);
	device const uchar *grow_b = gate_b + ulong(le) * p.gate_b_exp_bytes + ulong(r)  * ulong(p.gate_b_row_bytes);
	device const uint  *urow_w = up_w   + ulong(le) * p.up_w_exp_words   + ulong(ur) * ulong(p.up_w_row_words);
	device const uchar *urow_s = up_s   + ulong(le) * p.up_s_exp_bytes   + ulong(ur) * ulong(p.up_s_row_bytes);
	device const uchar *urow_b = up_b   + ulong(le) * p.up_b_exp_bytes   + ulong(ur) * ulong(p.up_b_row_bytes);

	const float g = dot_mlx_3plane_any(p.gate_bits, p.gate_group_size, xt,
					   grow_w, grow_s, grow_b,
					   p.gate_scale_dtype, p.gate_bias_dtype, p.d_model, lane);
	const float u = dot_mlx_3plane_any(p.up_bits, p.up_group_size, xt,
					   urow_w, urow_s, urow_b,
					   p.up_scale_dtype, p.up_bias_dtype, p.d_model, lane);
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = silu_f32(g) * u;
}

/* -------------------------------------------------------------------------- */
/* 4. moe_down_weighted_reduce_mlx_*: 3-plane down projection + reduce        */
/*    Grid: (ceil(d_model / 4), n_tokens, 1), 128 threads                     */
/* -------------------------------------------------------------------------- */

template <uint G, bool IS_Q8>
inline void moe_down_weighted_reduce_mlx_impl(device const float        *moe_act,
					      device const uint         *down_w,
					      device const uchar        *down_s,
					      device const uchar        *down_b,
					      device const int          *expert_ids,
					      device const float        *expert_weights,
					      device float              *out,
					      constant MlxMoeDownParams &p,
					      uint2 tgid,
					      uint  sg,
					      uint  lane,
					      uint  n_sg)
{
	const uint r = tgid.x * n_sg + sg;
	const uint t = tgid.y;
	if (r >= p.d_model || t >= p.n_tokens)
		return;

	float acc = 0.0f;
	for (uint s = 0u; s < p.top_k; s++) {
		const uint tk = t * p.top_k + s;
		const int eid = expert_ids[tk];
		if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
			continue;
		const uint le = uint(eid) - p.exp_start;
		device const float *act    = moe_act + ulong(tk) * ulong(p.d_ff_exp);
		device const uint  *drow_w = down_w + ulong(le) * p.down_w_exp_words + ulong(r) * ulong(p.down_w_row_words);
		device const uchar *drow_s = down_s + ulong(le) * p.down_s_exp_bytes + ulong(r) * ulong(p.down_s_row_bytes);
		device const uchar *drow_b = down_b + ulong(le) * p.down_b_exp_bytes + ulong(r) * ulong(p.down_b_row_bytes);
		const float dv = IS_Q8
			? dot_mlx_3plane_q8_simd<G>(act, drow_w, drow_s, drow_b, p.scale_dtype, p.bias_dtype, p.d_ff_exp, lane)
			: dot_mlx_3plane_q4_simd<G>(act, drow_w, drow_s, drow_b, p.scale_dtype, p.bias_dtype, p.d_ff_exp, lane);
		acc = fma(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[ulong(t) * ulong(p.d_model) + ulong(r)] = acc;
}

#define DEFINE_MOE_DOWN_MLX_KERNEL(NAME, G, IS_Q8)                                             \
kernel void NAME(device const float        *moe_act        [[buffer(0)]],                      \
		 device const uint         *down_w         [[buffer(1)]],                      \
		 device const uchar        *down_s         [[buffer(2)]],                      \
		 device const uchar        *down_b         [[buffer(3)]],                      \
		 device const int          *expert_ids     [[buffer(4)]],                      \
		 device const float        *expert_weights [[buffer(5)]],                      \
		 device float              *out            [[buffer(6)]],                      \
		 constant MlxMoeDownParams &p              [[buffer(7)]],                      \
		 uint2 tgid                                [[threadgroup_position_in_grid]],   \
		 uint  sg                                  [[simdgroup_index_in_threadgroup]], \
		 uint  lane                                [[thread_index_in_simdgroup]],      \
		 uint  n_sg                                [[simdgroups_per_threadgroup]])     \
{                                                                                              \
	moe_down_weighted_reduce_mlx_impl<G, IS_Q8>(moe_act, down_w, down_s, down_b,           \
						    expert_ids, expert_weights, out, p,        \
						    tgid, sg, lane, n_sg);                     \
}

DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q4_g32,  32u,  false)
DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q4_g64,  64u,  false)
DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q4_g128, 128u, false)
DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q8_g32,  32u,  true)
DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q8_g64,  64u,  true)
DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q8_g128, 128u, true)

#endif /* CINDER_ENGINE_QUANT_MLX_METAL */
