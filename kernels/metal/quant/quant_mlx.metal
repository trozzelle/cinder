/*
 * Cinder: engine/kernels/quant_mlx.metal
 *
 * Native zero-copy 3-plane MLX Affine Metal 4 MSL kernels:
 *   - Plane 0: W_u32  (device const uint *)  packed 2/3/4/5/6/8-bit weights
 *   - Plane 1: scales (device const uchar *) native F32 / F16 / BF16 per-group scales
 *   - Plane 2: biases (device const uchar *) native F32 / F16 / BF16 per-group biases
 *
 * Supports independent scale_dtype and bias_dtype across bits in {2,3,4,5,6,8}
 * and group sizes in {32,64,128}.
 */
#ifndef CINDER_ENGINE_QUANT_MLX_METAL
#define CINDER_ENGINE_QUANT_MLX_METAL

/*
 * Unpack element `idx` in [0..31] from a 32-element MLX Affine chunk (`BITS` uint32 words)
 * stored as a contiguous little-endian bitstream.
 */
template <uint BITS>
inline uint mlx_unpack_32(device const uint *w32, uint idx)
{
	constexpr uint kMask = (1u << BITS) - 1u;
	const uint bit_off   = idx * BITS;
	const uint wi        = bit_off >> 5;
	const uint sh        = bit_off & 31u;
	uint q = w32[wi] >> sh;
	if (BITS == 3u || BITS == 5u || BITS == 6u) {
		if (sh + BITS > 32u)
			q |= w32[wi + 1u] << (32u - sh);
	}
	return q & kMask;
}

/* -------------------------------------------------------------------------- */
/* Cooperative [64 x 32] 3-plane weight tile loader (matrix-core GEMM B)      */
/*                                                                            */
/* 128 threads fill sh_B[64][LD]: thread t owns weight row n = t >> 1 and the  */
/* 16 k-elements [16 * (t & 1), +16) of the BK = 32 step starting at k0. Group */
/* sizes 32 / 64 / 128 are multiples of BK, so one (scale, bias) pair serves   */
/* the whole step: w = fma(float(q), scale[k0 / G], bias[k0 / G]). Rows >=     */
/* n_valid are zero filled. Shared by the Metal 3.1 (_mma, LD = 36) and Metal 4 */
/* (_mpp, LD = 32) kernels; the Metal 4 companion library defines              */
/* CINDER_METAL4_COMPANION so only this loader is pulled in.                   */
/* -------------------------------------------------------------------------- */

template <uint BITS, typename T_TILE, uint LD>
inline void mlx_load_b_tile(threadgroup T_TILE *sh_B,
			    device const uint  *W_u32,
			    device const uchar *scales,
			    device const uchar *biases,
			    uint                w_row_words,
			    uint                s_row_bytes,
			    uint                b_row_bytes,
			    uint                scale_dtype,
			    uint                bias_dtype,
			    uint                group_size,
			    uint                n_valid,
			    uint                k0,
			    uint                tid)
{
	const uint n = tid >> 1;
	const uint h = tid & 1u;
	float v[16];
	if (n < n_valid) {
		device const uint  *w_row = W_u32  + ulong(n) * ulong(w_row_words);
		device const uchar *s_row = scales + ulong(n) * ulong(s_row_bytes);
		device const uchar *b_row = biases + ulong(n) * ulong(b_row_bytes);
		const uint g    = k0 / group_size;
		const float sc  = read_plane_scalar_f32(s_row, scale_dtype, ulong(g));
		const float bi  = read_plane_scalar_f32(b_row, bias_dtype,  ulong(g));
		device const uint *w32 = w_row + ulong(k0 >> 5) * ulong(BITS);
		if (BITS == 2u) {
			const uint w = w32[h];
			#pragma unroll
			for (uint j = 0u; j < 16u; j++)
				v[j] = fma(float((w >> (2u * j)) & 0x3u), sc, bi);
		} else if (BITS == 3u) {
			const uint w0 = w32[h];
			const uint w1 = w32[h + 1u];
			const uint base_bit = h * 16u;
			#pragma unroll
			for (uint j = 0u; j < 16u; j++) {
				const uint bo = base_bit + j * 3u;
				const uint sh = bo & 31u;
				uint q = (bo < 32u ? w0 : w1) >> sh;
				if (bo < 32u && sh + 3u > 32u)
					q |= w1 << (32u - sh);
				v[j] = fma(float(q & 0x7u), sc, bi);
			}
		} else if (BITS == 4u) {
			const uint w0 = w32[h * 2u];
			const uint w1 = w32[h * 2u + 1u];
			#pragma unroll
			for (uint j = 0u; j < 8u; j++) {
				v[j]      = fma(float((w0 >> (4u * j)) & 0xFu), sc, bi);
				v[8u + j] = fma(float((w1 >> (4u * j)) & 0xFu), sc, bi);
			}
		} else if (BITS == 5u) {
			const uint w0 = w32[h * 2u];
			const uint w1 = w32[h * 2u + 1u];
			const uint w2 = w32[h * 2u + 2u];
			const uint base_bit = h * 16u;
			#pragma unroll
			for (uint j = 0u; j < 16u; j++) {
				const uint bo = base_bit + j * 5u;
				const uint wi = bo >> 5;
				const uint sh = bo & 31u;
				const uint lo = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : w2);
				uint q = lo >> sh;
				if (sh + 5u > 32u) {
					const uint hi = (wi == 0u) ? w1 : w2;
					q |= hi << (32u - sh);
				}
				v[j] = fma(float(q & 0x1Fu), sc, bi);
			}
		} else if (BITS == 6u) {
			const uint w0 = w32[h * 3u];
			const uint w1 = w32[h * 3u + 1u];
			const uint w2 = w32[h * 3u + 2u];
			#pragma unroll
			for (uint j = 0u; j < 16u; j++) {
				const uint bo = j * 6u;
				const uint wi = bo >> 5;
				const uint sh = bo & 31u;
				const uint lo = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : w2);
				uint q = lo >> sh;
				if (sh + 6u > 32u) {
					const uint hi = (wi == 0u) ? w1 : w2;
					q |= hi << (32u - sh);
				}
				v[j] = fma(float(q & 0x3Fu), sc, bi);
			}
		} else { /* BITS == 8u */
			#pragma unroll
			for (uint wi = 0u; wi < 4u; wi++) {
				const uint w = w32[h * 4u + wi];
				#pragma unroll
				for (uint b = 0u; b < 4u; b++)
					v[wi * 4u + b] = fma(float((w >> (8u * b)) & 0xFFu), sc, bi);
			}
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
/* Vectorized simdgroup dot-product primitives (32 lanes -> scalar sum)       */
/* -------------------------------------------------------------------------- */

template <uint BITS>
inline float dot_mlx_3plane_bits_simd(device const float *x,
				      device const uint  *w_row,
				      device const uchar *s_row,
				      device const uchar *b_row,
				      uint scale_dtype,
				      uint bias_dtype,
				      uint group_size,
				      uint K,
				      uint lane)
{
	const uint nb            = K / group_size;
	const uint chunks        = group_size >> 5;
	const uint words_per_grp = chunks * BITS;
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		const float sc = read_plane_scalar_f32(s_row, scale_dtype, ulong(b));
		const float bi = read_plane_scalar_f32(b_row, bias_dtype,  ulong(b));
		device const uint  *wg = w_row + ulong(b) * ulong(words_per_grp);
		device const float *xb = x + ulong(b) * ulong(group_size);

		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint c = 0u; c < chunks; c++) {
			const uint q   = mlx_unpack_32<BITS>(wg + ulong(c) * ulong(BITS), lane);
			const float xv = xb[c * 32u + lane];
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
	switch (bits) {
	case 2u: return dot_mlx_3plane_bits_simd<2u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, group_size, K, lane);
	case 3u: return dot_mlx_3plane_bits_simd<3u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, group_size, K, lane);
	case 4u: return dot_mlx_3plane_bits_simd<4u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, group_size, K, lane);
	case 5u: return dot_mlx_3plane_bits_simd<5u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, group_size, K, lane);
	case 6u: return dot_mlx_3plane_bits_simd<6u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, group_size, K, lane);
	case 8u: return dot_mlx_3plane_bits_simd<8u>(x, w_row, s_row, b_row, scale_dtype, bias_dtype, group_size, K, lane);
	default: return 0.0f;
	}
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup_mlx: zero-copy 3-plane embedding lookup                    */
/*    Grid: (n_tokens, 1, 1) threadgroups, 256 threads per threadgroup        */
/* -------------------------------------------------------------------------- */

template <uint BITS>
inline void embed_lookup_mlx_bits(device const uint  *w_row,
				  device const uchar *s_row,
				  device const uchar *b_row,
				  device float       *dst,
				  uint d,
				  uint G,
				  uint scale_dtype,
				  uint bias_dtype,
				  uint sg,
				  uint lane,
				  uint n_sg)
{
	const uint nb            = d / G;
	const uint chunks        = G >> 5;
	const uint words_per_grp = chunks * BITS;
	for (uint b = sg; b < nb; b += n_sg) {
		const float sc = read_plane_scalar_f32(s_row, scale_dtype, ulong(b));
		const float bi = read_plane_scalar_f32(b_row, bias_dtype,  ulong(b));
		device const uint *wg = w_row + ulong(b) * ulong(words_per_grp);
		for (uint c = 0u; c < chunks; c++) {
			const uint q = mlx_unpack_32<BITS>(wg + ulong(c) * ulong(BITS), lane);
			dst[ulong(b) * ulong(G) + ulong(c * 32u + lane)] = fma(float(q), sc, bi);
		}
	}
}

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

	if ((G != 32u && G != 64u && G != 128u) || (d % G) != 0u) {
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = 0.0f;
		return;
	}

	switch (p.bits) {
	case 2u: embed_lookup_mlx_bits<2u>(w_row, s_row, b_row, dst, d, G, p.scale_dtype, p.bias_dtype, sg, lane, n_sg); return;
	case 3u: embed_lookup_mlx_bits<3u>(w_row, s_row, b_row, dst, d, G, p.scale_dtype, p.bias_dtype, sg, lane, n_sg); return;
	case 4u: embed_lookup_mlx_bits<4u>(w_row, s_row, b_row, dst, d, G, p.scale_dtype, p.bias_dtype, sg, lane, n_sg); return;
	case 5u: embed_lookup_mlx_bits<5u>(w_row, s_row, b_row, dst, d, G, p.scale_dtype, p.bias_dtype, sg, lane, n_sg); return;
	case 6u: embed_lookup_mlx_bits<6u>(w_row, s_row, b_row, dst, d, G, p.scale_dtype, p.bias_dtype, sg, lane, n_sg); return;
	case 8u: embed_lookup_mlx_bits<8u>(w_row, s_row, b_row, dst, d, G, p.scale_dtype, p.bias_dtype, sg, lane, n_sg); return;
	default:
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. matmul_mlx_q{2,3,4,5,6,8}: 3-plane decode (nt==1) & 4-tok prefill       */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1) TGs, 128 threads             */
/* -------------------------------------------------------------------------- */

template <uint BITS>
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
		const float s = dot_mlx_3plane_bits_simd<BITS>(xt, w_row, s_row, b_row,
							       p.scale_dtype, p.bias_dtype,
							       p.group_size, p.K, lane);
		if (lane == 0u)
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = s + bv;
		return;
	}

	const ulong K64 = ulong(p.K);
	device const float *x0 = X + ulong(t0 + 0u) * K64;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K64;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K64;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K64;

	const uint G             = p.group_size;
	const uint nb            = p.K / G;
	const uint chunks        = G >> 5;
	const uint words_per_grp = chunks * BITS;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		const float sc = read_plane_scalar_f32(s_row, p.scale_dtype, ulong(b));
		const float bi = read_plane_scalar_f32(b_row, p.bias_dtype,  ulong(b));
		device const uint *wg = w_row + ulong(b) * ulong(words_per_grp);
		const ulong b_off = ulong(b) * ulong(G);

		for (uint c = 0u; c < chunks; c++) {
			const uint q    = mlx_unpack_32<BITS>(wg + ulong(c) * ulong(BITS), lane);
			const float wf  = fma(sc, float(q), bi);
			const ulong idx = b_off + ulong(c * 32u + lane);
			s0 = fma(x0[idx], wf, s0);
			s1 = fma(x1[idx], wf, s1);
			s2 = fma(x2[idx], wf, s2);
			s3 = fma(x3[idx], wf, s3);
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

#define DEFINE_MATMUL_MLX_KERNEL(NAME, BITS)                                                   \
kernel void NAME(device const float       *X      [[buffer(0)]],                               \
		 device const uint        *W_u32  [[buffer(1)]],                               \
		 device const uchar       *scales [[buffer(2)]],                               \
		 device const uchar       *biases [[buffer(3)]],                               \
		 device const float       *bias   [[buffer(4)]],                               \
		 device float             *Y      [[buffer(5)]],                               \
		 constant MlxMatmulParams &p      [[buffer(6)]],                               \
		 uint2 tgid                       [[threadgroup_position_in_grid]],            \
		 uint  sg                         [[simdgroup_index_in_threadgroup]],          \
		 uint  lane                       [[thread_index_in_simdgroup]],               \
		 uint  n_sg                       [[simdgroups_per_threadgroup]])              \
{                                                                                              \
	matmul_mlx_3plane_impl<BITS>(X, W_u32, scales, biases, bias, Y, p,                     \
				     tgid, sg, lane, n_sg);                                    \
}

DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q2, 2u)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q3, 3u)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q4, 4u)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q5, 5u)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q6, 6u)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q8, 8u)

/* -------------------------------------------------------------------------- */
/* 3. moe_gate_up_swiglu_mlx_*: 3-plane fused or split gate+up+SwiGLU         */
/*    Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), 128 threads            */
/* -------------------------------------------------------------------------- */

template <uint BITS>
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

	device const float *xt     = X      + ulong(t) * ulong(p.d_model);
	device const uint  *grow_w = gate_w + ulong(le) * p.gate_w_exp_words + ulong(r)  * ulong(p.gate_w_row_words);
	device const uchar *grow_s = gate_s + ulong(le) * p.gate_s_exp_bytes + ulong(r)  * ulong(p.gate_s_row_bytes);
	device const uchar *grow_b = gate_b + ulong(le) * p.gate_b_exp_bytes + ulong(r)  * ulong(p.gate_b_row_bytes);
	device const uint  *urow_w = up_w   + ulong(le) * p.up_w_exp_words   + ulong(ur) * ulong(p.up_w_row_words);
	device const uchar *urow_s = up_s   + ulong(le) * p.up_s_exp_bytes   + ulong(ur) * ulong(p.up_s_row_bytes);
	device const uchar *urow_b = up_b   + ulong(le) * p.up_b_exp_bytes   + ulong(ur) * ulong(p.up_b_row_bytes);

	const float g = dot_mlx_3plane_bits_simd<BITS>(xt, grow_w, grow_s, grow_b,
						       p.gate_scale_dtype, p.gate_bias_dtype,
						       p.gate_group_size, p.d_model, lane);
	const float u = dot_mlx_3plane_bits_simd<BITS>(xt, urow_w, urow_s, urow_b,
						       p.up_scale_dtype, p.up_bias_dtype,
						       p.up_group_size, p.d_model, lane);
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_MLX_KERNEL(NAME, BITS)                                              \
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
{                                                                                              \
	moe_gate_up_swiglu_mlx_impl<BITS>(X, gate_w, gate_s, gate_b, up_w, up_s, up_b,         \
					  expert_ids, moe_act, p, tgid, sg, lane, n_sg);       \
}

DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q2, 2u)
DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q3, 3u)
DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q4, 4u)
DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q5, 5u)
DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q6, 6u)
DEFINE_MOE_GATE_UP_MLX_KERNEL(moe_gate_up_swiglu_mlx_q8, 8u)

/* Fallback when split MLX gate_exps and up_exps differ in bit width */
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

template <uint BITS>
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
		const float dv = dot_mlx_3plane_bits_simd<BITS>(act, drow_w, drow_s, drow_b,
								p.scale_dtype, p.bias_dtype,
								p.group_size, p.d_ff_exp, lane);
		acc = fma(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[ulong(t) * ulong(p.d_model) + ulong(r)] = acc;
}

#define DEFINE_MOE_DOWN_MLX_KERNEL(NAME, BITS)                                                 \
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
	moe_down_weighted_reduce_mlx_impl<BITS>(moe_act, down_w, down_s, down_b,               \
						expert_ids, expert_weights, out, p,            \
						tgid, sg, lane, n_sg);                         \
}

DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q2, 2u)
DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q3, 3u)
DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q4, 4u)
DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q5, 5u)
DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q6, 6u)
DEFINE_MOE_DOWN_MLX_KERNEL(moe_down_weighted_reduce_mlx_q8, 8u)

/* -------------------------------------------------------------------------- */
/* Metal 3.1 simdgroup_matrix GEMM: matmul_mlx_q{2,3,4,5,6,8}_mma             */
/*   Grid: (ceil(R / 64), ceil(n_tokens / 32), 1) TGs, 128 threads             */
/*   Same buffer bindings as the scalar matmul_mlx_* kernels; selected for     */
/*   n_tokens >= kWmmaMinTokens.                                               */
/* -------------------------------------------------------------------------- */

template <uint BITS, typename T_MMA>
inline void matmul_mlx_mma_impl(device const float       *X,
				device const uint        *W_u32,
				device const uchar       *scales,
				device const uchar       *biases,
				device const float       *bias,
				device float             *Y,
				constant MlxMatmulParams &p,
				threadgroup float        *sh_C,
				uint2                     tgid,
				uint                      tid,
				uint                      sg)
{
	const uint n0 = tgid.x * MMA_BN;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;

	threadgroup T_MMA *sh_A = (threadgroup T_MMA *)sh_C;
	threadgroup T_MMA *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const uint  *Wt = W_u32  + ulong(n0) * ulong(p.w_row_words);
	device const uchar *St = scales + ulong(n0) * ulong(p.s_row_bytes);
	device const uchar *Bt = biases + ulong(n0) * ulong(p.b_row_bytes);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, X, m0, k0, p.n_tokens, p.K, tid);
		mlx_load_b_tile<BITS, T_MMA, MMA_LD>(sh_B, Wt, St, Bt,
						     p.w_row_words, p.s_row_bytes, p.b_row_bytes,
						     p.scale_dtype, p.bias_dtype, p.group_size,
						     n_valid, k0, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<T_MMA>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, Y, bias, p.has_bias, acc, m0, n0, p.n_tokens, p.R,
				 sg_m, sg_n, tid);
}

#define DEFINE_MATMUL_MLX_MMA_KERNEL(NAME, BITS)                                             \
kernel void NAME(device const float       *X      [[buffer(0)]],                             \
		 device const uint        *W_u32  [[buffer(1)]],                             \
		 device const uchar       *scales [[buffer(2)]],                             \
		 device const uchar       *biases [[buffer(3)]],                             \
		 device const float       *bias   [[buffer(4)]],                             \
		 device float             *Y      [[buffer(5)]],                             \
		 constant MlxMatmulParams &p      [[buffer(6)]],                             \
		 uint2 tgid                       [[threadgroup_position_in_grid]],          \
		 uint  tid                        [[thread_index_in_threadgroup]],           \
		 uint  sg                         [[simdgroup_index_in_threadgroup]])        \
{                                                                                            \
	threadgroup float sh_mem[MMA_SMEM_FLOATS];                                           \
	matmul_mlx_mma_impl<BITS, half>(X, W_u32, scales, biases, bias, Y, p, sh_mem,        \
					tgid, tid, sg);                                      \
}

DEFINE_MATMUL_MLX_MMA_KERNEL(matmul_mlx_q2_mma, 2u)
DEFINE_MATMUL_MLX_MMA_KERNEL(matmul_mlx_q3_mma, 3u)
DEFINE_MATMUL_MLX_MMA_KERNEL(matmul_mlx_q4_mma, 4u)
DEFINE_MATMUL_MLX_MMA_KERNEL(matmul_mlx_q5_mma, 5u)
DEFINE_MATMUL_MLX_MMA_KERNEL(matmul_mlx_q6_mma, 6u)
DEFINE_MATMUL_MLX_MMA_KERNEL(matmul_mlx_q8_mma, 8u)

/* -------------------------------------------------------------------------- */
/* Token-grouped MoE GEMMs (indirect dispatch, one tile of <= 32 rows of one   */
/* local expert per threadgroup):                                              */
/*   moe_grouped_gate_up_swiglu_mlx_*_mma  Grid: (ceil(d_ff_exp / 64), tiles)  */
/*   moe_grouped_down_mlx_*_mma            Grid: (ceil(d_model  / 64), tiles)  */
/* The down weight rides in the gate_* fields of MetalMoeGroupedMlxParams.     */
/* -------------------------------------------------------------------------- */

template <uint BITS, typename T_MMA>
inline void moe_grouped_gate_up_mlx_mma_impl(device const float                *sorted_x,
					     device const uint                 *gate_w,
					     device const uchar                *gate_s,
					     device const uchar                *gate_b,
					     device const uint                 *up_w,
					     device const uchar                *up_s,
					     device const uchar                *up_b,
					     device const MetalMoeTileDesc     *tile_map,
					     device float                      *sorted_act,
					     constant MetalMoeGroupedMlxParams &p,
					     threadgroup float                 *sh_mem,
					     uint2                              tgid,
					     uint                               tid,
					     uint                               sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup T_MMA *sh_A  = (threadgroup T_MMA *)sh_mem;
	threadgroup T_MMA *sh_Bg = sh_A + MMA_BM * MMA_LD;
	threadgroup T_MMA *sh_Bu = sh_Bg + MMA_BN * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	const uint ur0     = p.up_row_offset + n0;
	device const float *Xt  = sorted_x + ulong(td.m_start) * ulong(p.K);
	device const uint  *Gw  = gate_w + ulong(td.local_exp) * p.gate_w_exp_words + ulong(n0) * ulong(p.gate_w_row_words);
	device const uchar *Gs  = gate_s + ulong(td.local_exp) * p.gate_s_exp_bytes + ulong(n0) * ulong(p.gate_s_row_bytes);
	device const uchar *Gb  = gate_b + ulong(td.local_exp) * p.gate_b_exp_bytes + ulong(n0) * ulong(p.gate_b_row_bytes);
	device const uint  *Uw  = up_w   + ulong(td.local_exp) * p.up_w_exp_words   + ulong(ur0) * ulong(p.up_w_row_words);
	device const uchar *Us  = up_s   + ulong(td.local_exp) * p.up_s_exp_bytes   + ulong(ur0) * ulong(p.up_s_row_bytes);
	device const uchar *Ub  = up_b   + ulong(td.local_exp) * p.up_b_exp_bytes   + ulong(ur0) * ulong(p.up_b_row_bytes);

	simdgroup_float8x8 acc_g[2][4];
	simdgroup_float8x8 acc_u[2][4];
	metal_mma_zero_acc(acc_g);
	metal_mma_zero_acc(acc_u);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		mlx_load_b_tile<BITS, T_MMA, MMA_LD>(sh_Bg, Gw, Gs, Gb,
						     p.gate_w_row_words, p.gate_s_row_bytes, p.gate_b_row_bytes,
						     p.gate_scale_dtype, p.gate_bias_dtype, p.gate_group_size,
						     n_valid, k0, tid);
		mlx_load_b_tile<BITS, T_MMA, MMA_LD>(sh_Bu, Uw, Us, Ub,
						     p.up_w_row_words, p.up_s_row_bytes, p.up_b_row_bytes,
						     p.up_scale_dtype, p.up_bias_dtype, p.up_group_size,
						     n_valid, k0, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep2<T_MMA>(sh_A, sh_Bg, sh_Bu, acc_g, acc_u, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_swiglu_store(sh_mem, sorted_act + ulong(td.m_start) * ulong(p.R),
					acc_g, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

template <uint BITS, typename T_MMA>
inline void moe_grouped_down_mlx_mma_impl(device const float                *sorted_act,
					  device const uint                 *down_w,
					  device const uchar                *down_s,
					  device const uchar                *down_b,
					  device const MetalMoeTileDesc     *tile_map,
					  device float                      *sorted_out,
					  constant MetalMoeGroupedMlxParams &p,
					  threadgroup float                 *sh_C,
					  uint2                              tgid,
					  uint                               tid,
					  uint                               sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup T_MMA *sh_A = (threadgroup T_MMA *)sh_C;
	threadgroup T_MMA *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *Xt = sorted_act + ulong(td.m_start) * ulong(p.K);
	device const uint  *Dw = down_w + ulong(td.local_exp) * p.gate_w_exp_words + ulong(n0) * ulong(p.gate_w_row_words);
	device const uchar *Ds = down_s + ulong(td.local_exp) * p.gate_s_exp_bytes + ulong(n0) * ulong(p.gate_s_row_bytes);
	device const uchar *Db = down_b + ulong(td.local_exp) * p.gate_b_exp_bytes + ulong(n0) * ulong(p.gate_b_row_bytes);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		mlx_load_b_tile<BITS, T_MMA, MMA_LD>(sh_B, Dw, Ds, Db,
						     p.gate_w_row_words, p.gate_s_row_bytes, p.gate_b_row_bytes,
						     p.gate_scale_dtype, p.gate_bias_dtype, p.gate_group_size,
						     n_valid, k0, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<T_MMA>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, sorted_out + ulong(td.m_start) * ulong(p.R), sorted_out, 0u,
				 acc, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

#define DEFINE_MOE_GROUPED_MLX_MMA_KERNELS(SUFFIX, BITS)                                             \
kernel void moe_grouped_gate_up_swiglu_mlx_##SUFFIX##_mma(                                          \
		device const float                 *sorted_x   [[buffer(0)]],                       \
		device const uint                  *gate_w     [[buffer(1)]],                       \
		device const uchar                 *gate_s     [[buffer(2)]],                       \
		device const uchar                 *gate_b     [[buffer(3)]],                       \
		device const uint                  *up_w       [[buffer(4)]],                       \
		device const uchar                 *up_s       [[buffer(5)]],                       \
		device const uchar                 *up_b       [[buffer(6)]],                       \
		device const MetalMoeTileDesc      *tile_map   [[buffer(7)]],                       \
		device float                       *sorted_act [[buffer(8)]],                       \
		constant MetalMoeGroupedMlxParams  &p          [[buffer(9)]],                       \
		uint2 tgid                                      [[threadgroup_position_in_grid]],   \
		uint  tid                                       [[thread_index_in_threadgroup]],    \
		uint  sg                                        [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_GATE_UP_FLOATS];                                           \
	moe_grouped_gate_up_mlx_mma_impl<BITS, half>(sorted_x, gate_w, gate_s, gate_b,               \
						     up_w, up_s, up_b, tile_map, sorted_act,         \
						     p, sh_mem, tgid, tid, sg);                      \
}                                                                                                    \
kernel void moe_grouped_down_mlx_##SUFFIX##_mma(                                                    \
		device const float                 *sorted_act [[buffer(0)]],                       \
		device const uint                  *down_w     [[buffer(1)]],                       \
		device const uchar                 *down_s     [[buffer(2)]],                       \
		device const uchar                 *down_b     [[buffer(3)]],                       \
		device const MetalMoeTileDesc      *tile_map   [[buffer(4)]],                       \
		device float                       *sorted_out [[buffer(5)]],                       \
		constant MetalMoeGroupedMlxParams  &p          [[buffer(6)]],                       \
		uint2 tgid                                      [[threadgroup_position_in_grid]],   \
		uint  tid                                       [[thread_index_in_threadgroup]],    \
		uint  sg                                        [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_FLOATS];                                                   \
	moe_grouped_down_mlx_mma_impl<BITS, half>(sorted_act, down_w, down_s, down_b,                \
						  tile_map, sorted_out, p, sh_mem, tgid, tid, sg);   \
}

DEFINE_MOE_GROUPED_MLX_MMA_KERNELS(q2, 2u)
DEFINE_MOE_GROUPED_MLX_MMA_KERNELS(q3, 3u)
DEFINE_MOE_GROUPED_MLX_MMA_KERNELS(q4, 4u)
DEFINE_MOE_GROUPED_MLX_MMA_KERNELS(q5, 5u)
DEFINE_MOE_GROUPED_MLX_MMA_KERNELS(q6, 6u)
DEFINE_MOE_GROUPED_MLX_MMA_KERNELS(q8, 8u)

/* -------------------------------------------------------------------------- */
/* Sparse-block exact GEMV for HeadScreen exact verification                  */
/*   Grid: (grid_blocks * 32, n_tokens, 1), TG: (128, 1, 1)                   */
/* -------------------------------------------------------------------------- */

kernel void matmul_mlx_blocks(device const float          *X            [[buffer(0)]],
			      device const uint           *W_u32        [[buffer(1)]],
			      device const uchar          *scales       [[buffer(2)]],
			      device const uchar          *biases       [[buffer(3)]],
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

	device const float *xt    = X + ulong(t) * ulong(p.K);
	device const uint  *w_row = W_u32 + ((ulong(r) * ulong(p.w_row_bytes)) >> 2);
	device const uchar *s_row = scales + ulong(r) * ulong(p.s_row_bytes);
	device const uchar *b_row = biases + ulong(r) * ulong(p.b_row_bytes);
	const float         dot   = dot_mlx_3plane_any(p.bits, p.group_size, xt, w_row, s_row, b_row,
						       p.scale_dtype, p.bias_dtype, p.K, lane);
	if (lane == 0u)
		Y[out_idx] = dot;
}

#endif /* CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_MLX_METAL */
