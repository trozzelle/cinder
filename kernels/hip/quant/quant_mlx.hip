/*
 * Cinder: engine/kernels/quant_mlx.hip
 *
 * Native zero-copy 3-plane MLX Affine HIP 7 kernels for AMD R9700 (gfx1201, Wave32):
 *   Reads raw safetensors planes directly without CPU repacking:
 *     - plane 0: W_u32  (const uint32_t *) packed little-endian 2/3/4/5/6/8-bit weights
 *     - plane 1: scales (const uint8_t  *) native F16 / BF16 / F32 per-group scales
 *     - plane 2: biases (const uint8_t  *) native F16 / BF16 / F32 per-group biases
 *   Supports independent scale_dtype and bias_dtype, group sizes 32 / 64 / 128,
 *   and 2/3/4/5/6/8-bit quantization across:
 *     - embed_lookup_mlx
 *     - matmul_mlx_q{2,3,4,5,6,8}
 *     - moe_gate_up_swiglu_mlx_q{2,3,4,5,6,8} + moe_gate_up_swiglu_mlx_generic
 *     - moe_down_weighted_reduce_mlx_q{2,3,4,5,6,8}
 *     - matmul_mlx_q{2,3,4,5,6,8}_wmma (n_tokens >= 8, RDNA 4 WMMA tiles)
 *     - moe_grouped_gate_up_swiglu_mlx_q{2,3,4,5,6,8}_wmma (token-grouped MoE)
 *     - moe_grouped_down_mlx_q{2,3,4,5,6,8}_wmma
 */
#ifndef CINDER_QUANT_MLX_HIP
#define CINDER_QUANT_MLX_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* Wave32 3-plane MLX Affine dot-product primitives (valid in lane 0)         */
/* -------------------------------------------------------------------------- */

template <uint32_t BITS>
__device__ __forceinline__ uint32_t mlx_unpack_32(const uint32_t *w32, uint32_t idx)
{
	constexpr uint32_t kMask = (1u << BITS) - 1u;
	const uint32_t bit_off = idx * BITS;
	const uint32_t wi      = bit_off >> 5;
	const uint32_t sh      = bit_off & 31u;
	uint32_t q = w32[wi] >> sh;
	if constexpr (BITS == 3u || BITS == 5u || BITS == 6u) {
		if (sh + BITS > 32u)
			q |= w32[wi + 1u] << (32u - sh);
	}
	return q & kMask;
}

template <uint32_t BITS>
__device__ __forceinline__ float dot_mlx_3plane_bits_wave32(const float    *x,
							    const uint32_t *w_row,
							    const uint8_t  *s_row,
							    const uint8_t  *b_row,
							    uint32_t        K,
							    uint32_t        group_size,
							    uint32_t        scale_dtype,
							    uint32_t        bias_dtype,
							    uint32_t        lane)
{
	const uint32_t nb           = K / group_size;
	const uint32_t chunks_per_g = group_size >> 5;
	const uint32_t words_per_g  = chunks_per_g * BITS;
	float sum = 0.0f;

	for (uint32_t g = 0u; g < nb; g++) {
		const float sc = read_plane_scalar_f32(s_row, scale_dtype, static_cast<uint64_t>(g));
		const float bi = read_plane_scalar_f32(b_row, bias_dtype, static_cast<uint64_t>(g));
		const uint32_t *wg = w_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
		const float    *xb = x     + static_cast<uint64_t>(g) * static_cast<uint64_t>(group_size);

		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint32_t c = 0u; c < chunks_per_g; c++) {
			const uint32_t q  = mlx_unpack_32<BITS>(wg + static_cast<uint64_t>(c) * BITS, lane);
			const float    xv = xb[c * 32u + lane];
			acc_q = fmaf(xv, static_cast<float>(q), acc_q);
			acc_x += xv;
		}
		sum = fmaf(sc, acc_q, fmaf(bi, acc_x, sum));
	}
	return wave32_sum(sum);
}

__device__ __forceinline__ float dot_mlx_3plane_any_wave32(uint32_t        bits,
							   uint32_t        group_size,
							   const float    *x,
							   const uint32_t *w_row,
							   const uint8_t  *s_row,
							   const uint8_t  *b_row,
							   uint32_t        K,
							   uint32_t        scale_dtype,
							   uint32_t        bias_dtype,
							   uint32_t        lane)
{
	if (group_size != 32u && group_size != 64u && group_size != 128u)
		return 0.0f;
	switch (bits) {
	case 2u: return dot_mlx_3plane_bits_wave32<2u>(x, w_row, s_row, b_row, K, group_size, scale_dtype, bias_dtype, lane);
	case 3u: return dot_mlx_3plane_bits_wave32<3u>(x, w_row, s_row, b_row, K, group_size, scale_dtype, bias_dtype, lane);
	case 4u: return dot_mlx_3plane_bits_wave32<4u>(x, w_row, s_row, b_row, K, group_size, scale_dtype, bias_dtype, lane);
	case 5u: return dot_mlx_3plane_bits_wave32<5u>(x, w_row, s_row, b_row, K, group_size, scale_dtype, bias_dtype, lane);
	case 6u: return dot_mlx_3plane_bits_wave32<6u>(x, w_row, s_row, b_row, K, group_size, scale_dtype, bias_dtype, lane);
	case 8u: return dot_mlx_3plane_bits_wave32<8u>(x, w_row, s_row, b_row, K, group_size, scale_dtype, bias_dtype, lane);
	default: return 0.0f;
	}
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup_mlx: 3-plane MLX Affine embedding lookup -> FP32 [T, D]    */
/*    Grid: (n_tokens, 1, 1), Block: (256, 1, 1) (8 wave32 warps)             */
/* -------------------------------------------------------------------------- */

template <uint32_t BITS>
__device__ __forceinline__ void embed_lookup_mlx_bits(const uint32_t *w_row,
						      const uint8_t  *s_row,
						      const uint8_t  *b_row,
						      float          *dst,
						      uint32_t        d_model,
						      uint32_t        group_size,
						      uint32_t        scale_dtype,
						      uint32_t        bias_dtype,
						      uint32_t        warp,
						      uint32_t        lane,
						      uint32_t        n_warps)
{
	const uint32_t nb           = d_model / group_size;
	const uint32_t chunks_per_g = group_size >> 5;
	const uint32_t words_per_g  = chunks_per_g * BITS;

	for (uint32_t g = warp; g < nb; g += n_warps) {
		const float sc = read_plane_scalar_f32(s_row, scale_dtype, static_cast<uint64_t>(g));
		const float bi = read_plane_scalar_f32(b_row, bias_dtype, static_cast<uint64_t>(g));
		const uint32_t *wg = w_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
		for (uint32_t c = 0u; c < chunks_per_g; c++) {
			const uint32_t q = mlx_unpack_32<BITS>(wg + static_cast<uint64_t>(c) * BITS, lane);
			dst[g * group_size + c * 32u + lane] = fmaf(static_cast<float>(q), sc, bi);
		}
	}
}

extern "C" __global__ __launch_bounds__(256) void embed_lookup_mlx(const uint32_t *W_u32,
								   const uint8_t  *scales,
								   const uint8_t  *biases,
								   const int32_t  *token_ids,
								   float          *out,
								   uint32_t        n_tokens,
								   uint32_t        d_model,
								   uint32_t        bits,
								   uint32_t        group_size,
								   uint32_t        scale_dtype,
								   uint32_t        bias_dtype,
								   uint32_t        w_row_bytes,
								   uint32_t        s_row_bytes,
								   uint32_t        b_row_bytes,
								   int32_t         single_tok_id)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_tokens)
		return;

	float *dst = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(d_model);
	if ((bits != 2u && bits != 3u && bits != 4u && bits != 5u && bits != 6u && bits != 8u) ||
	    (group_size != 32u && group_size != 64u && group_size != 128u)) {
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = 0.0f;
		return;
	}

	const uint32_t tok = (single_tok_id >= 0)
			     ? static_cast<uint32_t>(single_tok_id)
			     : static_cast<uint32_t>(token_ids[tgid]);
	const uint32_t *w_row = W_u32  + ((static_cast<uint64_t>(tok) * static_cast<uint64_t>(w_row_bytes)) >> 2);
	const uint8_t  *s_row = scales + static_cast<uint64_t>(tok) * static_cast<uint64_t>(s_row_bytes);
	const uint8_t  *b_row = biases + static_cast<uint64_t>(tok) * static_cast<uint64_t>(b_row_bytes);

	switch (bits) {
	case 2u: embed_lookup_mlx_bits<2u>(w_row, s_row, b_row, dst, d_model, group_size, scale_dtype, bias_dtype, warp, lane, n_warps); break;
	case 3u: embed_lookup_mlx_bits<3u>(w_row, s_row, b_row, dst, d_model, group_size, scale_dtype, bias_dtype, warp, lane, n_warps); break;
	case 4u: embed_lookup_mlx_bits<4u>(w_row, s_row, b_row, dst, d_model, group_size, scale_dtype, bias_dtype, warp, lane, n_warps); break;
	case 5u: embed_lookup_mlx_bits<5u>(w_row, s_row, b_row, dst, d_model, group_size, scale_dtype, bias_dtype, warp, lane, n_warps); break;
	case 6u: embed_lookup_mlx_bits<6u>(w_row, s_row, b_row, dst, d_model, group_size, scale_dtype, bias_dtype, warp, lane, n_warps); break;
	case 8u: embed_lookup_mlx_bits<8u>(w_row, s_row, b_row, dst, d_model, group_size, scale_dtype, bias_dtype, warp, lane, n_warps); break;
	default: break;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. matmul_mlx_q{2,3,4,5,6,8}: 3-plane decode + 8-token tiled prefill      */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 8), 1), Block: (128, 1, 1)          */
/* -------------------------------------------------------------------------- */

template <uint32_t BITS>
__device__ __forceinline__ void matmul_mlx_3plane_hip_impl(const float    *X,
							   const uint32_t *W_u32,
							   const uint8_t  *scales,
							   const uint8_t  *biases,
							   const float    *bias,
							   float          *Y,
							   uint32_t        n_tokens,
							   uint32_t        K,
							   uint32_t        R,
							   uint32_t        group_size,
							   uint32_t        scale_dtype,
							   uint32_t        bias_dtype,
							   uint32_t        w_row_bytes,
							   uint32_t        s_row_bytes,
							   uint32_t        b_row_bytes,
							   uint32_t        has_bias)
{
	if (group_size != 32u && group_size != 64u && group_size != 128u)
		return;
	const uint32_t n_sg = blockDim.x >> 5;
	const uint32_t sg   = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t r    = blockIdx.x * n_sg + sg;
	const uint32_t t0   = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;

	const uint32_t  nt    = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint32_t *w_row = W_u32  + ((static_cast<uint64_t>(r) * static_cast<uint64_t>(w_row_bytes)) >> 2);
	const uint8_t  *s_row = scales + static_cast<uint64_t>(r) * static_cast<uint64_t>(s_row_bytes);
	const uint8_t  *b_row = biases + static_cast<uint64_t>(r) * static_cast<uint64_t>(b_row_bytes);
	const float     bv    = (has_bias != 0u) ? bias[r] : 0.0f;

	if (nt == 1u) {
		const float *xt = X + static_cast<uint64_t>(t0) * static_cast<uint64_t>(K);
		const float s = dot_mlx_3plane_bits_wave32<BITS>(xt, w_row, s_row, b_row, K, group_size, scale_dtype, bias_dtype, lane);
		if (lane == 0u)
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = s + bv;
		return;
	}

	const uint64_t K64          = static_cast<uint64_t>(K);
	const float   *xbase        = X + static_cast<uint64_t>(t0) * K64;
	const uint32_t nb           = K / group_size;
	const uint32_t chunks_per_g = group_size >> 5;
	const uint32_t words_per_g  = chunks_per_g * BITS;

	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t g = 0u; g < nb; g++) {
		const float sc = read_plane_scalar_f32(s_row, scale_dtype, static_cast<uint64_t>(g));
		const float bi = read_plane_scalar_f32(b_row, bias_dtype, static_cast<uint64_t>(g));
		const uint32_t *wg    = w_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
		const uint64_t  g_off = static_cast<uint64_t>(g) * static_cast<uint64_t>(group_size);

		for (uint32_t c = 0u; c < chunks_per_g; c++) {
			const uint32_t q   = mlx_unpack_32<BITS>(wg + static_cast<uint64_t>(c) * BITS, lane);
			const float    wf  = fmaf(sc, static_cast<float>(q), bi);
			const uint64_t idx = g_off + static_cast<uint64_t>(c * 32u + lane);
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt)
					sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + idx], wf, sum[ti]);
			}
		}
	}

#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			const float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

#define DEFINE_MATMUL_MLX_3PLANE_HIP(NAME, BITS)                                    \
extern "C" __global__ __launch_bounds__(128) void NAME(const float    *X,           \
						       const uint32_t *W_u32,       \
						       const uint8_t  *scales,      \
						       const uint8_t  *biases,      \
						       const float    *bias,        \
						       float          *Y,           \
						       uint32_t        n_tokens,    \
						       uint32_t        K,           \
						       uint32_t        R,           \
						       uint32_t        group_size,  \
						       uint32_t        scale_dtype, \
						       uint32_t        bias_dtype,  \
						       uint32_t        w_row_bytes, \
						       uint32_t        s_row_bytes, \
						       uint32_t        b_row_bytes, \
						       uint32_t        has_bias)    \
{                                                                                   \
	matmul_mlx_3plane_hip_impl<BITS>(X, W_u32, scales, biases, bias, Y,         \
					 n_tokens, K, R, group_size, scale_dtype,   \
					 bias_dtype, w_row_bytes, s_row_bytes,      \
					 b_row_bytes, has_bias);                    \
}

DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q2, 2u)
DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q3, 3u)
DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q4, 4u)
DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q5, 5u)
DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q6, 6u)
DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q8, 8u)

#undef DEFINE_MATMUL_MLX_3PLANE_HIP

/* -------------------------------------------------------------------------- */
/* 3. MoE Expert Gate+Up SwiGLU (fused via up_row_offset, split, & mixed)     */
/*    Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)     */
/* -------------------------------------------------------------------------- */

template <uint32_t BITS>
__device__ __forceinline__ void moe_gate_up_swiglu_mlx_hip_impl(const float    *X,
								const uint32_t *g_w,
								const uint8_t  *g_s,
								const uint8_t  *g_b,
								const uint32_t *u_w,
								const uint8_t  *u_s,
								const uint8_t  *u_b,
								const int32_t  *expert_ids,
								float          *moe_act,
								uint32_t        n_tokens,
								uint32_t        d_model,
								uint32_t        d_ff_exp,
								uint32_t        top_k,
								uint32_t        exp_start,
								uint32_t        exp_end,
								uint32_t        gate_group_size,
								uint32_t        up_group_size,
								uint32_t        g_scale_dtype,
								uint32_t        g_bias_dtype,
								uint32_t        u_scale_dtype,
								uint32_t        u_bias_dtype,
								uint32_t        g_w_row_bytes,
								uint32_t        g_s_row_bytes,
								uint32_t        g_b_row_bytes,
								uint32_t        u_w_row_bytes,
								uint32_t        u_s_row_bytes,
								uint32_t        u_b_row_bytes,
								uint64_t        g_w_exp_stride,
								uint64_t        g_s_exp_stride,
								uint64_t        g_b_exp_stride,
								uint64_t        u_w_exp_stride,
								uint64_t        u_s_exp_stride,
								uint64_t        u_b_exp_stride,
								uint32_t        up_row_offset)
{
	if ((gate_group_size != 32u && gate_group_size != 64u && gate_group_size != 128u) ||
	    (up_group_size   != 32u && up_group_size   != 64u && up_group_size   != 128u))
		return;
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint64_t le = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
	const uint32_t t  = tk / top_k;
	const uint64_t gr = static_cast<uint64_t>(r);
	const uint64_t ur = static_cast<uint64_t>(r) + static_cast<uint64_t>(up_row_offset);
	const float   *xt = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);

	const uint32_t *gw_row = g_w + ((le * g_w_exp_stride + gr * static_cast<uint64_t>(g_w_row_bytes)) >> 2);
	const uint8_t  *gs_row = g_s +   le * g_s_exp_stride + gr * static_cast<uint64_t>(g_s_row_bytes);
	const uint8_t  *gb_row = g_b +   le * g_b_exp_stride + gr * static_cast<uint64_t>(g_b_row_bytes);

	const uint32_t *uw_row = u_w + ((le * u_w_exp_stride + ur * static_cast<uint64_t>(u_w_row_bytes)) >> 2);
	const uint8_t  *us_row = u_s +   le * u_s_exp_stride + ur * static_cast<uint64_t>(u_s_row_bytes);
	const uint8_t  *ub_row = u_b +   le * u_b_exp_stride + ur * static_cast<uint64_t>(u_b_row_bytes);

	const float g = dot_mlx_3plane_bits_wave32<BITS>(xt, gw_row, gs_row, gb_row, d_model, gate_group_size, g_scale_dtype, g_bias_dtype, lane);
	const float u = dot_mlx_3plane_bits_wave32<BITS>(xt, uw_row, us_row, ub_row, d_model, up_group_size,   u_scale_dtype, u_bias_dtype, lane);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + gr] = silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_MLX_HIP(NAME, BITS)                                          \
extern "C" __global__ __launch_bounds__(128) void NAME(const float    *X,               \
						       const uint32_t *g_w,             \
						       const uint8_t  *g_s,             \
						       const uint8_t  *g_b,             \
						       const uint32_t *u_w,             \
						       const uint8_t  *u_s,             \
						       const uint8_t  *u_b,             \
						       const int32_t  *expert_ids,      \
						       float          *moe_act,         \
						       uint32_t        n_tokens,        \
						       uint32_t        d_model,         \
						       uint32_t        d_ff_exp,        \
						       uint32_t        top_k,           \
						       uint32_t        exp_start,       \
						       uint32_t        exp_end,         \
						       uint32_t        gate_group_size, \
						       uint32_t        up_group_size,   \
						       uint32_t        g_scale_dtype,   \
						       uint32_t        g_bias_dtype,    \
						       uint32_t        u_scale_dtype,   \
						       uint32_t        u_bias_dtype,    \
						       uint32_t        g_w_row_bytes,   \
						       uint32_t        g_s_row_bytes,   \
						       uint32_t        g_b_row_bytes,   \
						       uint32_t        u_w_row_bytes,   \
						       uint32_t        u_s_row_bytes,   \
						       uint32_t        u_b_row_bytes,   \
						       uint64_t        g_w_exp_stride,  \
						       uint64_t        g_s_exp_stride,  \
						       uint64_t        g_b_exp_stride,  \
						       uint64_t        u_w_exp_stride,  \
						       uint64_t        u_s_exp_stride,  \
						       uint64_t        u_b_exp_stride,  \
						       uint32_t        up_row_offset)   \
{                                                                                       \
	moe_gate_up_swiglu_mlx_hip_impl<BITS>(X, g_w, g_s, g_b, u_w, u_s, u_b,          \
					      expert_ids, moe_act, n_tokens,            \
					      d_model, d_ff_exp, top_k, exp_start,      \
					      exp_end, gate_group_size, up_group_size,  \
					      g_scale_dtype, g_bias_dtype,              \
					      u_scale_dtype, u_bias_dtype,              \
					      g_w_row_bytes, g_s_row_bytes,             \
					      g_b_row_bytes, u_w_row_bytes,             \
					      u_s_row_bytes, u_b_row_bytes,             \
					      g_w_exp_stride, g_s_exp_stride,           \
					      g_b_exp_stride, u_w_exp_stride,           \
					      u_s_exp_stride, u_b_exp_stride,           \
					      up_row_offset);                           \
}

DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q2, 2u)
DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q3, 3u)
DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q4, 4u)
DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q5, 5u)
DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q6, 6u)
DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q8, 8u)

#undef DEFINE_MOE_GATE_UP_MLX_HIP

/* Mixed-parameter fallback when gate and up use different MLX (bits, group_size) */
extern "C" __global__ __launch_bounds__(128) void moe_gate_up_swiglu_mlx_generic(
	const float    *X,
	const uint32_t *g_w,
	const uint8_t  *g_s,
	const uint8_t  *g_b,
	const uint32_t *u_w,
	const uint8_t  *u_s,
	const uint8_t  *u_b,
	const int32_t  *expert_ids,
	float          *moe_act,
	uint32_t        n_tokens,
	uint32_t        d_model,
	uint32_t        d_ff_exp,
	uint32_t        top_k,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        g_bits,
	uint32_t        g_group_size,
	uint32_t        u_bits,
	uint32_t        u_group_size,
	uint32_t        g_scale_dtype,
	uint32_t        g_bias_dtype,
	uint32_t        u_scale_dtype,
	uint32_t        u_bias_dtype,
	uint32_t        g_w_row_bytes,
	uint32_t        g_s_row_bytes,
	uint32_t        g_b_row_bytes,
	uint32_t        u_w_row_bytes,
	uint32_t        u_s_row_bytes,
	uint32_t        u_b_row_bytes,
	uint64_t        g_w_exp_stride,
	uint64_t        g_s_exp_stride,
	uint64_t        g_b_exp_stride,
	uint64_t        u_w_exp_stride,
	uint64_t        u_s_exp_stride,
	uint64_t        u_b_exp_stride,
	uint32_t        up_row_offset)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint64_t le = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
	const uint32_t t  = tk / top_k;
	const uint64_t gr = static_cast<uint64_t>(r);
	const uint64_t ur = static_cast<uint64_t>(r) + static_cast<uint64_t>(up_row_offset);
	const float   *xt = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);

	const uint32_t *gw_row = g_w + ((le * g_w_exp_stride + gr * static_cast<uint64_t>(g_w_row_bytes)) >> 2);
	const uint8_t  *gs_row = g_s +   le * g_s_exp_stride + gr * static_cast<uint64_t>(g_s_row_bytes);
	const uint8_t  *gb_row = g_b +   le * g_b_exp_stride + gr * static_cast<uint64_t>(g_b_row_bytes);

	const uint32_t *uw_row = u_w + ((le * u_w_exp_stride + ur * static_cast<uint64_t>(u_w_row_bytes)) >> 2);
	const uint8_t  *us_row = u_s +   le * u_s_exp_stride + ur * static_cast<uint64_t>(u_s_row_bytes);
	const uint8_t  *ub_row = u_b +   le * u_b_exp_stride + ur * static_cast<uint64_t>(u_b_row_bytes);

	const float g = dot_mlx_3plane_any_wave32(g_bits, g_group_size, xt, gw_row, gs_row, gb_row,
						  d_model, g_scale_dtype, g_bias_dtype, lane);
	const float u = dot_mlx_3plane_any_wave32(u_bits, u_group_size, xt, uw_row, us_row, ub_row,
						  d_model, u_scale_dtype, u_bias_dtype, lane);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + gr] = silu_f32(g) * u;
}

/* -------------------------------------------------------------------------- */
/* 4. MoE Down Projection + Weighted Reduce (3-plane MLX Affine)              */
/*    Grid: (ceil(d_model / 4), n_tokens, 1), Block: (128, 1, 1)              */
/* -------------------------------------------------------------------------- */

template <uint32_t BITS>
__device__ __forceinline__ void moe_down_weighted_reduce_mlx_hip_impl(const float    *moe_act,
								      const uint32_t *d_w,
								      const uint8_t  *d_s,
								      const uint8_t  *d_b,
								      const int32_t  *expert_ids,
								      const float    *expert_weights,
								      float          *out,
								      uint32_t        n_tokens,
								      uint32_t        d_model,
								      uint32_t        d_ff_exp,
								      uint32_t        top_k,
								      uint32_t        exp_start,
								      uint32_t        exp_end,
								      uint32_t        group_size,
								      uint32_t        scale_dtype,
								      uint32_t        bias_dtype,
								      uint32_t        w_row_bytes,
								      uint32_t        s_row_bytes,
								      uint32_t        b_row_bytes,
								      uint64_t        w_exp_stride,
								      uint64_t        s_exp_stride,
								      uint64_t        b_exp_stride)
{
	if (group_size != 32u && group_size != 64u && group_size != 128u)
		return;
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t       = blockIdx.y;
	if (r >= d_model || t >= n_tokens)
		return;

	const uint64_t r64 = static_cast<uint64_t>(r);
	float acc = 0.0f;
	for (uint32_t s = 0u; s < top_k; s++) {
		const uint32_t tk = t * top_k + s;
		const int32_t eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue;
		const uint64_t le   = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
		const float   *act  = moe_act + static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp);
		const uint32_t *dw_row = d_w + ((le * w_exp_stride + r64 * static_cast<uint64_t>(w_row_bytes)) >> 2);
		const uint8_t  *ds_row = d_s +   le * s_exp_stride + r64 * static_cast<uint64_t>(s_row_bytes);
		const uint8_t  *db_row = d_b +   le * b_exp_stride + r64 * static_cast<uint64_t>(b_row_bytes);
		const float dv = dot_mlx_3plane_bits_wave32<BITS>(act, dw_row, ds_row, db_row, d_ff_exp, group_size, scale_dtype, bias_dtype, lane);
		acc = fmaf(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + r64] = acc;
}

#define DEFINE_MOE_DOWN_MLX_HIP(NAME, BITS)                                           \
extern "C" __global__ __launch_bounds__(128) void NAME(const float    *moe_act,       \
						       const uint32_t *d_w,           \
						       const uint8_t  *d_s,           \
						       const uint8_t  *d_b,           \
						       const int32_t  *expert_ids,    \
						       const float    *expert_weights,\
						       float          *out,           \
						       uint32_t        n_tokens,      \
						       uint32_t        d_model,       \
						       uint32_t        d_ff_exp,      \
						       uint32_t        top_k,         \
						       uint32_t        exp_start,     \
						       uint32_t        exp_end,       \
						       uint32_t        group_size,    \
						       uint32_t        scale_dtype,   \
						       uint32_t        bias_dtype,    \
						       uint32_t        w_row_bytes,   \
						       uint32_t        s_row_bytes,   \
						       uint32_t        b_row_bytes,   \
						       uint64_t        w_exp_stride,  \
						       uint64_t        s_exp_stride,  \
						       uint64_t        b_exp_stride)  \
{                                                                                     \
	moe_down_weighted_reduce_mlx_hip_impl<BITS>(moe_act, d_w, d_s, d_b,           \
						    expert_ids, expert_weights, out,  \
						    n_tokens, d_model, d_ff_exp,      \
						    top_k, exp_start, exp_end,        \
						    group_size, scale_dtype,          \
						    bias_dtype, w_row_bytes,          \
						    s_row_bytes, b_row_bytes,         \
						    w_exp_stride, s_exp_stride,       \
						    b_exp_stride);                    \
}

DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q2, 2u)
DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q3, 3u)
DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q4, 4u)
DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q5, 5u)
DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q6, 6u)
DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q8, 8u)

#undef DEFINE_MOE_DOWN_MLX_HIP

/* -------------------------------------------------------------------------- */
/* 5. Matrix-core (WMMA) dense GEMM + token-grouped MoE kernels (6 variants)  */
/*    matmul_mlx_q{2,3,4,5,6,8}_wmma,                                         */
/*    moe_grouped_gate_up_swiglu_mlx_q{2,3,4,5,6,8}_wmma and                  */
/*    moe_grouped_down_mlx_q{2,3,4,5,6,8}_wmma on 64 x 64 x 32 tiles          */
/*    (128 threads = 4 wave32s). Weights decode as scale * q + bias into f16  */
/*    LDS tiles feeding v_wmma_f32_16x16x16_f16 with FP32 accumulation.       */
/* -------------------------------------------------------------------------- */

/*
 * Stage B[n0 .. n0 + 64) x [k0, k0 + 32) of one MLX Affine matrix as sh_B[64][WMMA_LDS] (f16).
 * Thread (row = tid >> 1, kh = tid & 1) decodes elements [k0 + 16 * kh, +16) of weight row
 * row_off + n0 + row: w = scale[g] * q + bias[g], g = k / group_size. group_size is in {32, 64, 128}
 * and K % group_size == 0, so a BK step never straddles a group. Rows >= n_valid are zero.
 */
template <uint32_t BITS>
__device__ __forceinline__ void mlx_wmma_load_b_tile(gpu_f16       *sh_B,
						     const uint32_t *w_u32,
						     const uint8_t  *scales,
						     const uint8_t  *biases,
						     uint32_t        w_row_bytes,
						     uint32_t        s_row_bytes,
						     uint32_t        b_row_bytes,
						     uint32_t        group_size,
						     uint32_t        scale_dtype,
						     uint32_t        bias_dtype,
						     uint32_t        row_off,
						     uint32_t        n0,
						     uint32_t        n_valid,
						     uint32_t        k0,
						     uint32_t        K,
						     uint32_t        tid)
{
	const uint32_t row = tid >> 1;
	const uint32_t kh  = tid & 1u;
	gpu_f16      *dst = sh_B + row * WMMA_LDS + kh * 16u;
	const uint32_t n   = n0 + row;
	const uint32_t kb  = k0 + kh * 16u;
	if (n >= n_valid || kb >= K) {
		wmma_zero16<gpu_f16>(dst);
		return;
	}
	const uint64_t  nr  = static_cast<uint64_t>(n) + static_cast<uint64_t>(row_off);
	const uint32_t *wr  = w_u32 + ((nr * static_cast<uint64_t>(w_row_bytes)) >> 2);
	const uint32_t  g   = kb / group_size;
	const float     sc  = read_plane_scalar_f32(scales + nr * static_cast<uint64_t>(s_row_bytes),
						    scale_dtype, static_cast<uint64_t>(g));
	const float     bi  = read_plane_scalar_f32(biases + nr * static_cast<uint64_t>(b_row_bytes),
						    bias_dtype, static_cast<uint64_t>(g));
	const uint32_t *w32 = wr + static_cast<uint64_t>(k0 >> 5) * BITS;
	float v[16];
	if constexpr (BITS == 2u) {
		const uint32_t w = w32[kh];
#pragma unroll
		for (uint32_t j = 0u; j < 16u; j++)
			v[j] = fmaf(sc, static_cast<float>((w >> (2u * j)) & 0x3u), bi);
	} else if constexpr (BITS == 3u) {
		const uint32_t w0       = w32[kh];
		const uint32_t w1       = w32[kh + 1u];
		const uint32_t base_bit = kh * 16u;
#pragma unroll
		for (uint32_t j = 0u; j < 16u; j++) {
			const uint32_t bo = base_bit + j * 3u;
			const uint32_t wi = bo >> 5;
			const uint32_t sh = bo & 31u;
			uint32_t q = ((wi == 0u) ? w0 : w1) >> sh;
			if (sh + 3u > 32u)
				q |= w1 << (32u - sh);
			v[j] = fmaf(sc, static_cast<float>(q & 0x7u), bi);
		}
	} else if constexpr (BITS == 4u) {
		const uint32_t w0 = w32[kh * 2u];
		const uint32_t w1 = w32[kh * 2u + 1u];
#pragma unroll
		for (uint32_t b = 0u; b < 8u; b++)
			v[b] = fmaf(sc, static_cast<float>((w0 >> (4u * b)) & 0xFu), bi);
#pragma unroll
		for (uint32_t b = 0u; b < 8u; b++)
			v[8u + b] = fmaf(sc, static_cast<float>((w1 >> (4u * b)) & 0xFu), bi);
	} else if constexpr (BITS == 5u) {
		const uint32_t w0       = w32[kh * 2u];
		const uint32_t w1       = w32[kh * 2u + 1u];
		const uint32_t w2       = w32[kh * 2u + 2u];
		const uint32_t base_bit = kh * 16u;
#pragma unroll
		for (uint32_t j = 0u; j < 16u; j++) {
			const uint32_t bo = base_bit + j * 5u;
			const uint32_t wi = bo >> 5;
			const uint32_t sh = bo & 31u;
			const uint32_t lo = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : w2);
			uint32_t q = lo >> sh;
			if (sh + 5u > 32u) {
				const uint32_t hi = (wi == 0u) ? w1 : w2;
				q |= hi << (32u - sh);
			}
			v[j] = fmaf(sc, static_cast<float>(q & 0x1Fu), bi);
		}
	} else if constexpr (BITS == 6u) {
		const uint32_t w0 = w32[kh * 3u];
		const uint32_t w1 = w32[kh * 3u + 1u];
		const uint32_t w2 = w32[kh * 3u + 2u];
#pragma unroll
		for (uint32_t j = 0u; j < 16u; j++) {
			const uint32_t bo = j * 6u;
			const uint32_t wi = bo >> 5;
			const uint32_t sh = bo & 31u;
			const uint32_t lo = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : w2);
			uint32_t q = lo >> sh;
			if (sh + 6u > 32u) {
				const uint32_t hi = (wi == 0u) ? w1 : w2;
				q |= hi << (32u - sh);
			}
			v[j] = fmaf(sc, static_cast<float>(q & 0x3Fu), bi);
		}
	} else { /* BITS == 8u */
#pragma unroll
		for (uint32_t wi = 0u; wi < 4u; wi++) {
			const uint32_t w = w32[kh * 4u + wi];
#pragma unroll
			for (uint32_t b = 0u; b < 4u; b++)
				v[4u * wi + b] = fmaf(sc, static_cast<float>((w >> (8u * b)) & 0xFFu), bi);
		}
	}
	wmma_store_f32x16<gpu_f16>(dst, v);
}

template <uint32_t BITS>
__device__ __forceinline__ void matmul_mlx_wmma_impl(const float    *X,
						     const uint32_t *W_u32,
						     const uint8_t  *scales,
						     const uint8_t  *biases,
						     const float    *bias,
						     float          *Y,
						     uint32_t        n_tokens,
						     uint32_t        K,
						     uint32_t        R,
						     uint32_t        group_size,
						     uint32_t        scale_dtype,
						     uint32_t        bias_dtype,
						     uint32_t        w_row_bytes,
						     uint32_t        s_row_bytes,
						     uint32_t        b_row_bytes,
						     uint32_t        has_bias)
{
	if (group_size != 32u && group_size != 64u && group_size != 128u)
		return;
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;
	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;
	hip_wmma_gemm_block<gpu_f16>(X + static_cast<uint64_t>(m0) * K, rows_valid, K,
				      Y + static_cast<uint64_t>(m0) * R, R, bias, has_bias, n0, R,
				      [&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
					      mlx_wmma_load_b_tile<BITS>(
						      sh_B, W_u32, scales, biases, w_row_bytes,
						      s_row_bytes, b_row_bytes, group_size,
						      scale_dtype, bias_dtype, 0u, n0, R, k0, K, tid);
				      });
}

template <uint32_t BITS>
__device__ __forceinline__ void moe_grouped_gate_up_mlx_wmma_impl(const float      *sorted_x,
								  const uint32_t   *g_w,
								  const uint8_t    *g_s,
								  const uint8_t    *g_b,
								  const uint32_t   *u_w,
								  const uint8_t    *u_s,
								  const uint8_t    *u_b,
								  const HipMoeTile *tile_map,
								  const uint32_t   *tile_count,
								  float            *sorted_act,
								  uint32_t          d_model,
								  uint32_t          d_ff_exp,
								  uint32_t          gate_group_size,
								  uint32_t          up_group_size,
								  uint32_t          g_scale_dtype,
								  uint32_t          g_bias_dtype,
								  uint32_t          u_scale_dtype,
								  uint32_t          u_bias_dtype,
								  uint32_t          g_w_row_bytes,
								  uint32_t          g_s_row_bytes,
								  uint32_t          g_b_row_bytes,
								  uint32_t          u_w_row_bytes,
								  uint32_t          u_s_row_bytes,
								  uint32_t          u_b_row_bytes,
								  uint64_t          g_w_exp_stride,
								  uint64_t          g_s_exp_stride,
								  uint64_t          g_b_exp_stride,
								  uint64_t          u_w_exp_stride,
								  uint64_t          u_s_exp_stride,
								  uint64_t          u_b_exp_stride,
								  uint32_t          up_row_offset)
{
	if ((gate_group_size != 32u && gate_group_size != 64u && gate_group_size != 128u) ||
	    (up_group_size   != 32u && up_group_size   != 64u && up_group_size   != 128u))
		return;
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_ff_exp)
		return;
	const uint64_t  le = static_cast<uint64_t>(tile.local_exp);
	const uint32_t *gw = g_w + ((le * g_w_exp_stride) >> 2);
	const uint8_t  *gs = g_s + le * g_s_exp_stride;
	const uint8_t  *gb = g_b + le * g_b_exp_stride;
	const uint32_t *uw = u_w + ((le * u_w_exp_stride) >> 2);
	const uint8_t  *us = u_s + le * u_s_exp_stride;
	const uint8_t  *ub = u_b + le * u_b_exp_stride;
	hip_wmma_gemm2_swiglu_block<gpu_f16>(
		sorted_x + static_cast<uint64_t>(tile.m_start) * d_model, tile.m_len, d_model,
		sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp, d_ff_exp, n0, d_ff_exp,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			mlx_wmma_load_b_tile<BITS>(sh_B, gw, gs, gb, g_w_row_bytes, g_s_row_bytes,
						   g_b_row_bytes, gate_group_size, g_scale_dtype,
						   g_bias_dtype, 0u, n0, d_ff_exp, k0, d_model, tid);
		},
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			mlx_wmma_load_b_tile<BITS>(sh_B, uw, us, ub, u_w_row_bytes, u_s_row_bytes,
						   u_b_row_bytes, up_group_size, u_scale_dtype,
						   u_bias_dtype, up_row_offset, n0, d_ff_exp, k0, d_model, tid);
		});
}

template <uint32_t BITS>
__device__ __forceinline__ void moe_grouped_down_mlx_wmma_impl(const float      *sorted_act,
							       const uint32_t   *d_w,
							       const uint8_t    *d_s,
							       const uint8_t    *d_b,
							       const HipMoeTile *tile_map,
							       const uint32_t   *tile_count,
							       float            *sorted_out,
							       uint32_t          d_ff_exp,
							       uint32_t          d_model,
							       uint32_t          group_size,
							       uint32_t          scale_dtype,
							       uint32_t          bias_dtype,
							       uint32_t          w_row_bytes,
							       uint32_t          s_row_bytes,
							       uint32_t          b_row_bytes,
							       uint64_t          w_exp_stride,
							       uint64_t          s_exp_stride,
							       uint64_t          b_exp_stride)
{
	if (group_size != 32u && group_size != 64u && group_size != 128u)
		return;
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_model)
		return;
	const uint64_t  le = static_cast<uint64_t>(tile.local_exp);
	const uint32_t *dw = d_w + ((le * w_exp_stride) >> 2);
	const uint8_t  *ds = d_s + le * s_exp_stride;
	const uint8_t  *db = d_b + le * b_exp_stride;
	hip_wmma_gemm_block<gpu_f16>(
		sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp, tile.m_len, d_ff_exp,
		sorted_out + static_cast<uint64_t>(tile.m_start) * d_model, d_model, nullptr, 0u,
		n0, d_model,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			mlx_wmma_load_b_tile<BITS>(sh_B, dw, ds, db, w_row_bytes, s_row_bytes,
						   b_row_bytes, group_size, scale_dtype,
						   bias_dtype, 0u, n0, d_model, k0, d_ff_exp, tid);
		});
}

#define DEFINE_MLX_WMMA_HIP(VARIANT, BITS)                                                  \
extern "C" __global__ __launch_bounds__(128) void matmul_mlx_##VARIANT##_wmma(              \
	const float    *X,                                                                  \
	const uint32_t *W_u32,                                                              \
	const uint8_t  *scales,                                                             \
	const uint8_t  *biases,                                                             \
	const float    *bias,                                                               \
	float          *Y,                                                                  \
	uint32_t        n_tokens,                                                           \
	uint32_t        K,                                                                  \
	uint32_t        R,                                                                  \
	uint32_t        group_size,                                                         \
	uint32_t        scale_dtype,                                                        \
	uint32_t        bias_dtype,                                                         \
	uint32_t        w_row_bytes,                                                        \
	uint32_t        s_row_bytes,                                                        \
	uint32_t        b_row_bytes,                                                        \
	uint32_t        has_bias)                                                           \
{                                                                                           \
	matmul_mlx_wmma_impl<BITS>(X, W_u32, scales, biases, bias, Y, n_tokens, K, R,       \
				   group_size, scale_dtype, bias_dtype, w_row_bytes,        \
				   s_row_bytes, b_row_bytes, has_bias);                     \
}                                                                                           \
extern "C" __global__ __launch_bounds__(128) void                                           \
moe_grouped_gate_up_swiglu_mlx_##VARIANT##_wmma(const float      *sorted_x,                 \
						const uint32_t   *g_w,                      \
						const uint8_t    *g_s,                      \
						const uint8_t    *g_b,                      \
						const uint32_t   *u_w,                      \
						const uint8_t    *u_s,                      \
						const uint8_t    *u_b,                      \
						const HipMoeTile *tile_map,                 \
						const uint32_t   *tile_count,               \
						float            *sorted_act,               \
						uint32_t          d_model,                  \
						uint32_t          d_ff_exp,                 \
						uint32_t          gate_group_size,          \
						uint32_t          up_group_size,            \
						uint32_t          g_scale_dtype,            \
						uint32_t          g_bias_dtype,             \
						uint32_t          u_scale_dtype,            \
						uint32_t          u_bias_dtype,             \
						uint32_t          g_w_row_bytes,            \
						uint32_t          g_s_row_bytes,            \
						uint32_t          g_b_row_bytes,            \
						uint32_t          u_w_row_bytes,            \
						uint32_t          u_s_row_bytes,            \
						uint32_t          u_b_row_bytes,            \
						uint64_t          g_w_exp_stride,           \
						uint64_t          g_s_exp_stride,           \
						uint64_t          g_b_exp_stride,           \
						uint64_t          u_w_exp_stride,           \
						uint64_t          u_s_exp_stride,           \
						uint64_t          u_b_exp_stride,           \
						uint32_t          up_row_offset)            \
{                                                                                           \
	moe_grouped_gate_up_mlx_wmma_impl<BITS>(                                            \
		sorted_x, g_w, g_s, g_b, u_w, u_s, u_b, tile_map, tile_count, sorted_act,   \
		d_model, d_ff_exp, gate_group_size, up_group_size, g_scale_dtype,           \
		g_bias_dtype, u_scale_dtype, u_bias_dtype, g_w_row_bytes, g_s_row_bytes,    \
		g_b_row_bytes, u_w_row_bytes, u_s_row_bytes, u_b_row_bytes, g_w_exp_stride, \
		g_s_exp_stride, g_b_exp_stride, u_w_exp_stride, u_s_exp_stride,             \
		u_b_exp_stride, up_row_offset);                                             \
}                                                                                           \
extern "C" __global__ __launch_bounds__(128) void                                           \
moe_grouped_down_mlx_##VARIANT##_wmma(const float      *sorted_act,                         \
				      const uint32_t   *d_w,                                \
				      const uint8_t    *d_s,                                \
				      const uint8_t    *d_b,                                \
				      const HipMoeTile *tile_map,                           \
				      const uint32_t   *tile_count,                         \
				      float            *sorted_out,                         \
				      uint32_t          d_ff_exp,                           \
				      uint32_t          d_model,                            \
				      uint32_t          group_size,                         \
				      uint32_t          scale_dtype,                        \
				      uint32_t          bias_dtype,                         \
				      uint32_t          w_row_bytes,                        \
				      uint32_t          s_row_bytes,                        \
				      uint32_t          b_row_bytes,                        \
				      uint64_t          w_exp_stride,                       \
				      uint64_t          s_exp_stride,                       \
				      uint64_t          b_exp_stride)                       \
{                                                                                           \
	moe_grouped_down_mlx_wmma_impl<BITS>(                                               \
		sorted_act, d_w, d_s, d_b, tile_map, tile_count, sorted_out, d_ff_exp,      \
		d_model, group_size, scale_dtype, bias_dtype, w_row_bytes, s_row_bytes,     \
		b_row_bytes, w_exp_stride, s_exp_stride, b_exp_stride);                     \
}

DEFINE_MLX_WMMA_HIP(q2, 2u)
DEFINE_MLX_WMMA_HIP(q3, 3u)
DEFINE_MLX_WMMA_HIP(q4, 4u)
DEFINE_MLX_WMMA_HIP(q5, 5u)
DEFINE_MLX_WMMA_HIP(q6, 6u)
DEFINE_MLX_WMMA_HIP(q8, 8u)

#undef DEFINE_MLX_WMMA_HIP


/* -------------------------------------------------------------------------- */
/* Sparse-block exact GEMV for HeadScreen exact verification                  */
/*   Grid: (grid_blocks * 32, n_tokens, 1), Block: (128, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_mlx_blocks(
	const float    *X,
	const uint32_t *W_u32,
	const uint8_t  *scales,
	const uint8_t  *biases,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        bits,
	uint32_t        group_size,
	uint32_t        scale_dtype,
	uint32_t        bias_dtype,
	uint32_t        w_row_bytes,
	uint32_t        s_row_bytes,
	uint32_t        b_row_bytes,
	uint32_t        y_stride_floats,
	uint32_t        n_blocks,
	const uint8_t  *block_flags,
	const uint32_t *block_ids,
	const uint32_t *block_counts,
	uint32_t        max_hot_blocks,
	uint32_t        use_ids)
{
	const uint32_t warp       = threadIdx.x >> 5;
	const uint32_t lane       = threadIdx.x & 31u;
	const uint32_t slot       = blockIdx.x >> 5;
	const uint32_t sub        = blockIdx.x & 31u;
	const uint32_t t          = blockIdx.y;
	const uint32_t row_in_blk = (sub << 2) + warp;
	if (t >= n_tokens)
		return;

	uint32_t blk     = slot;
	uint64_t out_idx = 0ull;
	if (use_ids != 0u) {
		if (slot >= max_hot_blocks)
			return;
		out_idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(y_stride_floats) +
			  static_cast<uint64_t>(slot) * 128ull + static_cast<uint64_t>(row_in_blk);
		if (slot >= block_counts[t]) {
			if (lane == 0u)
				Y[out_idx] = -INFINITY;
			return;
		}
		blk = block_ids[static_cast<uint64_t>(t) * static_cast<uint64_t>(max_hot_blocks) + slot];
	} else {
		if (slot >= n_blocks)
			return;
		if (block_flags[static_cast<uint64_t>(t) * static_cast<uint64_t>(n_blocks) + slot] == 0u)
			return;
		out_idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(y_stride_floats) +
			  (static_cast<uint64_t>(blk) << 7) + static_cast<uint64_t>(row_in_blk);
	}

	const uint32_t r = (blk << 7) + row_in_blk;
	if (r >= R) {
		if (use_ids != 0u && lane == 0u)
			Y[out_idx] = -INFINITY;
		return;
	}

	const float    *xt    = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint32_t *w_row = W_u32 + ((static_cast<uint64_t>(r) * static_cast<uint64_t>(w_row_bytes)) >> 2);
	const uint8_t  *s_row = scales + static_cast<uint64_t>(r) * static_cast<uint64_t>(s_row_bytes);
	const uint8_t  *b_row = biases + static_cast<uint64_t>(r) * static_cast<uint64_t>(b_row_bytes);
	const float     dot   = dot_mlx_3plane_any_wave32(bits, group_size, xt, w_row, s_row, b_row,
							  K, scale_dtype, bias_dtype, lane);
	if (lane == 0u)
		Y[out_idx] = dot;
}

template <uint32_t BITS>
__device__ __forceinline__ void matmul_mlx_gate_up_swiglu_bits_impl(const float    *X,
								    const uint32_t *gw,
								    const uint8_t  *gs,
								    const uint8_t  *gb,
								    const uint32_t *uw,
								    const uint8_t  *us,
								    const uint8_t  *ub,
								    float          *Y,
								    uint32_t        n_tokens,
								    uint32_t        K,
								    uint32_t        R,
								    uint32_t        group_size,
								    uint32_t        gs_dtype,
								    uint32_t        gb_dtype,
								    uint32_t        us_dtype,
								    uint32_t        ub_dtype,
								    uint32_t        gw_rb,
								    uint32_t        gs_rb,
								    uint32_t        gb_rb,
								    uint32_t        uw_rb,
								    uint32_t        us_rb,
								    uint32_t        ub_rb)
{
	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	const uint32_t r    = blockIdx.x * 4u + warp;
	const uint32_t t    = blockIdx.y;
	if (r >= R || t >= n_tokens)
		return;

	const float    *xt     = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint32_t *gw_row = gw + ((static_cast<uint64_t>(r) * static_cast<uint64_t>(gw_rb)) >> 2);
	const uint8_t  *gs_row = gs + static_cast<uint64_t>(r) * static_cast<uint64_t>(gs_rb);
	const uint8_t  *gb_row = gb + static_cast<uint64_t>(r) * static_cast<uint64_t>(gb_rb);
	const uint32_t *uw_row = uw + ((static_cast<uint64_t>(r) * static_cast<uint64_t>(uw_rb)) >> 2);
	const uint8_t  *us_row = us + static_cast<uint64_t>(r) * static_cast<uint64_t>(us_rb);
	const uint8_t  *ub_row = ub + static_cast<uint64_t>(r) * static_cast<uint64_t>(ub_rb);

	const float g = dot_mlx_3plane_bits_wave32<BITS>(xt, gw_row, gs_row, gb_row, K, group_size, gs_dtype, gb_dtype, lane);
	const float u = dot_mlx_3plane_bits_wave32<BITS>(xt, uw_row, us_row, ub_row, K, group_size, us_dtype, ub_dtype, lane);
	if (lane == 0u)
		Y[static_cast<uint64_t>(t) * static_cast<uint64_t>(R) + r] = silu_f32(g) * u;
}

#define DEFINE_MATMUL_GATE_UP_MLX_HIP(NAME, BITS)                                          \
extern "C" __global__ __launch_bounds__(128) void NAME(const float    *X,                  \
						       const uint32_t *gw,                 \
						       const uint8_t  *gs,                 \
						       const uint8_t  *gb,                 \
						       const uint32_t *uw,                 \
						       const uint8_t  *us,                 \
						       const uint8_t  *ub,                 \
						       float          *Y,                  \
						       uint32_t        n_tokens,           \
						       uint32_t        K,                  \
						       uint32_t        R,                  \
						       uint32_t        group_size,         \
						       uint32_t        gs_dtype,           \
						       uint32_t        gb_dtype,           \
						       uint32_t        us_dtype,           \
						       uint32_t        ub_dtype,           \
						       uint32_t        gw_rb,              \
						       uint32_t        gs_rb,              \
						       uint32_t        gb_rb,              \
						       uint32_t        uw_rb,              \
						       uint32_t        us_rb,              \
						       uint32_t        ub_rb)              \
{                                                                                          \
	matmul_mlx_gate_up_swiglu_bits_impl<BITS>(X, gw, gs, gb, uw, us, ub, Y,            \
						  n_tokens, K, R, group_size,              \
						  gs_dtype, gb_dtype, us_dtype, ub_dtype,  \
						  gw_rb, gs_rb, gb_rb, uw_rb, us_rb, ub_rb); \
}

DEFINE_MATMUL_GATE_UP_MLX_HIP(matmul_mlx_gate_up_swiglu_q2, 2u)
DEFINE_MATMUL_GATE_UP_MLX_HIP(matmul_mlx_gate_up_swiglu_q3, 3u)
DEFINE_MATMUL_GATE_UP_MLX_HIP(matmul_mlx_gate_up_swiglu_q4, 4u)
DEFINE_MATMUL_GATE_UP_MLX_HIP(matmul_mlx_gate_up_swiglu_q5, 5u)
DEFINE_MATMUL_GATE_UP_MLX_HIP(matmul_mlx_gate_up_swiglu_q6, 6u)
DEFINE_MATMUL_GATE_UP_MLX_HIP(matmul_mlx_gate_up_swiglu_q8, 8u)
#undef DEFINE_MATMUL_GATE_UP_MLX_HIP
#endif /* CINDER_QUANT_MLX_HIP */
