/*
 * Cinder: engine/kernels/quant_mlx.hip
 *
 * Native zero-copy 3-plane MLX Affine HIP 7 kernels for AMD R9700 (gfx1201, Wave32):
 *   Reads raw safetensors planes directly without CPU repacking:
 *     - plane 0: W_u32  (const uint32_t *) packed little-endian 4-bit / 8-bit weights
 *     - plane 1: scales (const uint8_t  *) native F16 / BF16 / F32 per-group scales
 *     - plane 2: biases (const uint8_t  *) native F16 / BF16 / F32 per-group biases
 *   Supports independent scale_dtype and bias_dtype, group sizes 32 / 64 / 128,
 *   and 4-bit / 8-bit quantization across:
 *     - embed_lookup_mlx
 *     - matmul_mlx_q{4,8}_g{32,64,128}
 *     - moe_gate_up_swiglu_mlx_q{4,8}_g{32,64,128} + moe_gate_up_swiglu_mlx_generic
 *     - moe_down_weighted_reduce_mlx_q{4,8}_g{32,64,128}
 *     - matmul_mlx_q{4,8}_g{32,64,128}_wmma (n_tokens >= 8, RDNA 4 WMMA tiles)
 *     - moe_grouped_gate_up_swiglu_mlx_q{4,8}_g{32,64,128}_wmma (token-grouped MoE)
 *     - moe_grouped_down_mlx_q{4,8}_g{32,64,128}_wmma
 */
#ifndef CINDER_QUANT_MLX_HIP
#define CINDER_QUANT_MLX_HIP

#include "hip_common.hip"

/* -------------------------------------------------------------------------- */
/* Wave32 3-plane MLX Affine dot-product primitives (valid in lane 0)         */
/* -------------------------------------------------------------------------- */

template <uint32_t SB_MODE>
__device__ __forceinline__ void read_mlx_sb(const uint8_t *s_row,
					    const uint8_t *b_row,
					    uint32_t       scale_dtype,
					    uint32_t       bias_dtype,
					    uint64_t       grp,
					    float         &sc,
					    float         &bi)
{
	if constexpr (SB_MODE == PLANE_BF16) {
		(void)scale_dtype;
		(void)bias_dtype;
		sc = bf16_bits_to_f32(reinterpret_cast<const uint16_t *>(s_row)[grp]);
		bi = bf16_bits_to_f32(reinterpret_cast<const uint16_t *>(b_row)[grp]);
	} else if constexpr (SB_MODE == PLANE_F16) {
		(void)scale_dtype;
		(void)bias_dtype;
		sc = f16_bits_to_f32(reinterpret_cast<const uint16_t *>(s_row)[grp]);
		bi = f16_bits_to_f32(reinterpret_cast<const uint16_t *>(b_row)[grp]);
	} else {
		sc = read_plane_scalar_f32(s_row, scale_dtype, grp);
		bi = read_plane_scalar_f32(b_row, bias_dtype, grp);
	}
}

__device__ __forceinline__ float mlx_u8_to_f32(uint32_t q)
{
	return static_cast<float>(q);
}

__device__ __forceinline__ float mlx_sum_x8(const float4 &x0, const float4 &x1)
{
	return (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
}

__device__ __forceinline__ float mlx_sum_x4(const float4 &x0)
{
	return (x0.x + x0.y) + (x0.z + x0.w);
}

__device__ __forceinline__ void mlx_q4_u32_acc_q(uint32_t      w,
						 const float4 &x0,
						 const float4 &x1,
						 float        &acc_q)
{
	acc_q = fmaf(x0.x, mlx_u8_to_f32( w         & 0xFu), acc_q);
	acc_q = fmaf(x0.y, mlx_u8_to_f32((w >>  4u) & 0xFu), acc_q);
	acc_q = fmaf(x0.z, mlx_u8_to_f32((w >>  8u) & 0xFu), acc_q);
	acc_q = fmaf(x0.w, mlx_u8_to_f32((w >> 12u) & 0xFu), acc_q);
	acc_q = fmaf(x1.x, mlx_u8_to_f32((w >> 16u) & 0xFu), acc_q);
	acc_q = fmaf(x1.y, mlx_u8_to_f32((w >> 20u) & 0xFu), acc_q);
	acc_q = fmaf(x1.z, mlx_u8_to_f32((w >> 24u) & 0xFu), acc_q);
	acc_q = fmaf(x1.w, mlx_u8_to_f32((w >> 28u) & 0xFu), acc_q);
}

__device__ __forceinline__ void mlx_q4_u32_acc(uint32_t      w,
					       const float4 &x0,
					       const float4 &x1,
					       float        &acc_q,
					       float        &acc_x)
{
	mlx_q4_u32_acc_q(w, x0, x1, acc_q);
	acc_x += mlx_sum_x8(x0, x1);
}

__device__ __forceinline__ void mlx_q8_u32_acc_q(uint32_t      w,
						 const float4 &x0,
						 float        &acc_q)
{
	acc_q = fmaf(x0.x, mlx_u8_to_f32( w         & 0xFFu), acc_q);
	acc_q = fmaf(x0.y, mlx_u8_to_f32((w >>  8u) & 0xFFu), acc_q);
	acc_q = fmaf(x0.z, mlx_u8_to_f32((w >> 16u) & 0xFFu), acc_q);
	acc_q = fmaf(x0.w, mlx_u8_to_f32((w >> 24u) & 0xFFu), acc_q);
}

__device__ __forceinline__ void mlx_q8_u32_acc(uint32_t      w,
					       const float4 &x0,
					       float        &acc_q,
					       float        &acc_x)
{
	mlx_q8_u32_acc_q(w, x0, acc_q);
	acc_x += mlx_sum_x4(x0);
}

template <uint32_t G, uint32_t SB_MODE>
__device__ __forceinline__ float dot_mlx_3plane_q4_wave32_mode(const float    *x,
							       const uint32_t *w_row,
							       const uint8_t  *s_row,
							       const uint8_t  *b_row,
							       uint32_t        K,
							       uint32_t        scale_dtype,
							       uint32_t        bias_dtype,
							       uint32_t        lane)
{
	constexpr uint32_t kGrpShift = (G == 32u) ? 5u : ((G == 64u) ? 6u : 7u);
	float sum = 0.0f;
	uint32_t k0 = 0u;

	/* G = 64/128: each lane reads 1 uint2 (16 nibbles = 8 bytes) -> 256B coalesced warp load
	 * covering 512 elements per iteration; both words stay inside a single quantization group. */
	if constexpr (G >= 64u) {
		constexpr uint32_t kLaneShift512 = (G == 64u) ? 2u : 3u;
		if ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u) {
			for (; k0 + 512u <= K; k0 += 512u) {
				const uint2   w2 = reinterpret_cast<const uint2 *>(w_row + (k0 >> 3))[lane];
				const float4 *x4 = reinterpret_cast<const float4 *>(x + k0) + (lane << 2);

				float sc, bi;
				const uint64_t grp = static_cast<uint64_t>((k0 >> kGrpShift) + (lane >> kLaneShift512));
				read_mlx_sb<SB_MODE>(s_row, b_row, scale_dtype, bias_dtype, grp, sc, bi);

				float acc_q = 0.0f;
				float acc_x = 0.0f;
				mlx_q4_u32_acc(w2.x, x4[0], x4[1], acc_q, acc_x);
				mlx_q4_u32_acc(w2.y, x4[2], x4[3], acc_q, acc_x);
				sum = fmaf(sc, acc_q, fmaf(bi, acc_x, sum));
			}
		}
	}

	/* 256-element step: 1 uint32_t per lane (128B coalesced warp load) + 2x float4 X loads. */
	{
		constexpr uint32_t kLaneShift256 = (G == 32u) ? 2u : ((G == 64u) ? 3u : 4u);
		for (; k0 + 256u <= K; k0 += 256u) {
			const uint32_t w  = w_row[(k0 >> 3) + lane];
			const float4  *x4 = reinterpret_cast<const float4 *>(x + k0) + (lane << 1);
			const float4   x0 = x4[0];
			const float4   x1 = x4[1];

			float sc, bi;
			const uint64_t grp = static_cast<uint64_t>((k0 >> kGrpShift) + (lane >> kLaneShift256));
			read_mlx_sb<SB_MODE>(s_row, b_row, scale_dtype, bias_dtype, grp, sc, bi);

			float acc_q = 0.0f;
			float acc_x = 0.0f;
			mlx_q4_u32_acc(w, x0, x1, acc_q, acc_x);
			sum = fmaf(sc, acc_q, fmaf(bi, acc_x, sum));
		}
	}

	/* Scalar-group tail when K % 256 != 0. */
	const uint32_t nb             = K >> kGrpShift;
	const uint32_t words_per_g    = G >> 3;
	const uint32_t elems_per_lane = G >> 5;
	for (uint32_t g = (k0 >> kGrpShift); g < nb; g++) {
		float sc, bi;
		read_mlx_sb<SB_MODE>(s_row, b_row, scale_dtype, bias_dtype, static_cast<uint64_t>(g), sc, bi);
		const uint32_t *wg = w_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
		const float    *xb = x     + static_cast<uint64_t>(g) * static_cast<uint64_t>(G);

		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint32_t e = 0u; e < elems_per_lane; e++) {
			const uint32_t i  = e * 32u + lane;
			const uint32_t w  = wg[i >> 3];
			const uint32_t q  = (w >> ((i & 7u) * 4u)) & 0xFu;
			const float    xv = xb[i];
			acc_q = fmaf(xv, static_cast<float>(q), acc_q);
			acc_x += xv;
		}
		sum = fmaf(sc, acc_q, fmaf(bi, acc_x, sum));
	}
	return wave32_sum(sum);
}

template <uint32_t G>
__device__ __forceinline__ float dot_mlx_3plane_q4_wave32(const float    *x,
							  const uint32_t *w_row,
							  const uint8_t  *s_row,
							  const uint8_t  *b_row,
							  uint32_t        K,
							  uint32_t        scale_dtype,
							  uint32_t        bias_dtype,
							  uint32_t        lane)
{
	if (scale_dtype == PLANE_BF16 && bias_dtype == PLANE_BF16)
		return dot_mlx_3plane_q4_wave32_mode<G, PLANE_BF16>(
			x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
	if (scale_dtype == PLANE_F16 && bias_dtype == PLANE_F16)
		return dot_mlx_3plane_q4_wave32_mode<G, PLANE_F16>(
			x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
	return dot_mlx_3plane_q4_wave32_mode<G, 0u>(
		x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
}

template <uint32_t G, uint32_t SB_MODE>
__device__ __forceinline__ float dot_mlx_3plane_q8_wave32_mode(const float    *x,
							       const uint32_t *w_row,
							       const uint8_t  *s_row,
							       const uint8_t  *b_row,
							       uint32_t        K,
							       uint32_t        scale_dtype,
							       uint32_t        bias_dtype,
							       uint32_t        lane)
{
	constexpr uint32_t kGrpShift     = (G == 32u) ? 5u : ((G == 64u) ? 6u : 7u);
	constexpr uint32_t kLaneShift256 = (G == 32u) ? 2u : ((G == 64u) ? 3u : 4u);
	float sum = 0.0f;
	uint32_t k0 = 0u;

	/* 256-element step: 1 uint2 (8 bytes) per lane -> 256B coalesced warp load + 2x float4 X loads. */
	if ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u) {
		for (; k0 + 256u <= K; k0 += 256u) {
			const uint2   w2 = reinterpret_cast<const uint2 *>(w_row + (k0 >> 2))[lane];
			const float4 *x4 = reinterpret_cast<const float4 *>(x + k0) + (lane << 1);

			float sc, bi;
			const uint64_t grp = static_cast<uint64_t>((k0 >> kGrpShift) + (lane >> kLaneShift256));
			read_mlx_sb<SB_MODE>(s_row, b_row, scale_dtype, bias_dtype, grp, sc, bi);

			float acc_q = 0.0f;
			float acc_x = 0.0f;
			mlx_q8_u32_acc(w2.x, x4[0], acc_q, acc_x);
			mlx_q8_u32_acc(w2.y, x4[1], acc_q, acc_x);
			sum = fmaf(sc, acc_q, fmaf(bi, acc_x, sum));
		}
	}

	/* Scalar-group tail when K % 256 != 0. */
	const uint32_t nb             = K >> kGrpShift;
	const uint32_t words_per_g    = G >> 2;
	const uint32_t elems_per_lane = G >> 5;
	for (uint32_t g = (k0 >> kGrpShift); g < nb; g++) {
		float sc, bi;
		read_mlx_sb<SB_MODE>(s_row, b_row, scale_dtype, bias_dtype, static_cast<uint64_t>(g), sc, bi);
		const uint32_t *wg = w_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
		const float    *xb = x     + static_cast<uint64_t>(g) * static_cast<uint64_t>(G);

		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint32_t e = 0u; e < elems_per_lane; e++) {
			const uint32_t i  = e * 32u + lane;
			const uint32_t w  = wg[i >> 2];
			const uint32_t q  = (w >> ((i & 3u) * 8u)) & 0xFFu;
			const float    xv = xb[i];
			acc_q = fmaf(xv, static_cast<float>(q), acc_q);
			acc_x += xv;
		}
		sum = fmaf(sc, acc_q, fmaf(bi, acc_x, sum));
	}
	return wave32_sum(sum);
}

template <uint32_t G>
__device__ __forceinline__ float dot_mlx_3plane_q8_wave32(const float    *x,
							  const uint32_t *w_row,
							  const uint8_t  *s_row,
							  const uint8_t  *b_row,
							  uint32_t        K,
							  uint32_t        scale_dtype,
							  uint32_t        bias_dtype,
							  uint32_t        lane)
{
	if (scale_dtype == PLANE_BF16 && bias_dtype == PLANE_BF16)
		return dot_mlx_3plane_q8_wave32_mode<G, PLANE_BF16>(
			x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
	if (scale_dtype == PLANE_F16 && bias_dtype == PLANE_F16)
		return dot_mlx_3plane_q8_wave32_mode<G, PLANE_F16>(
			x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
	return dot_mlx_3plane_q8_wave32_mode<G, 0u>(
		x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
}

template <uint32_t G, uint32_t SB_MODE>
__device__ __forceinline__ void dot_mlx_3plane_q4_pair_wave32_mode(const float    *x,
								   const uint32_t *gw_row,
								   const uint8_t  *gs_row,
								   const uint8_t  *gb_row,
								   const uint32_t *uw_row,
								   const uint8_t  *us_row,
								   const uint8_t  *ub_row,
								   uint32_t        K,
								   uint32_t        g_scale_dtype,
								   uint32_t        g_bias_dtype,
								   uint32_t        u_scale_dtype,
								   uint32_t        u_bias_dtype,
								   uint32_t        lane,
								   float          &g_out,
								   float          &u_out)
{
	constexpr uint32_t kGrpShift = (G == 32u) ? 5u : ((G == 64u) ? 6u : 7u);
	float g_sum = 0.0f;
	float u_sum = 0.0f;
	uint32_t k0 = 0u;

	if constexpr (G >= 64u) {
		constexpr uint32_t kLaneShift512 = (G == 64u) ? 2u : 3u;
		if (((reinterpret_cast<uintptr_t>(gw_row) | reinterpret_cast<uintptr_t>(uw_row)) & 7u) == 0u) {
			for (; k0 + 512u <= K; k0 += 512u) {
				const uint2   gw2 = reinterpret_cast<const uint2 *>(gw_row + (k0 >> 3))[lane];
				const uint2   uw2 = reinterpret_cast<const uint2 *>(uw_row + (k0 >> 3))[lane];
				const float4 *x4  = reinterpret_cast<const float4 *>(x + k0) + (lane << 2);

				float gq = 0.0f, uq = 0.0f, acc_x = 0.0f;
				{
					const float4 xa = x4[0], xb = x4[1];
					acc_x += mlx_sum_x8(xa, xb);
					mlx_q4_u32_acc_q(gw2.x, xa, xb, gq);
					mlx_q4_u32_acc_q(uw2.x, xa, xb, uq);
				}
				{
					const float4 xa = x4[2], xb = x4[3];
					acc_x += mlx_sum_x8(xa, xb);
					mlx_q4_u32_acc_q(gw2.y, xa, xb, gq);
					mlx_q4_u32_acc_q(uw2.y, xa, xb, uq);
				}
				float gsc, gbi, usc, ubi;
				const uint64_t grp = static_cast<uint64_t>((k0 >> kGrpShift) + (lane >> kLaneShift512));
				read_mlx_sb<SB_MODE>(gs_row, gb_row, g_scale_dtype, g_bias_dtype, grp, gsc, gbi);
				read_mlx_sb<SB_MODE>(us_row, ub_row, u_scale_dtype, u_bias_dtype, grp, usc, ubi);
				g_sum = fmaf(gsc, gq, fmaf(gbi, acc_x, g_sum));
				u_sum = fmaf(usc, uq, fmaf(ubi, acc_x, u_sum));
			}
		}
	}

	{
		constexpr uint32_t kLaneShift256 = (G == 32u) ? 2u : ((G == 64u) ? 3u : 4u);
		for (; k0 + 256u <= K; k0 += 256u) {
			const uint32_t gw = gw_row[(k0 >> 3) + lane];
			const uint32_t uw = uw_row[(k0 >> 3) + lane];
			const float4  *x4 = reinterpret_cast<const float4 *>(x + k0) + (lane << 1);
			const float4   x0 = x4[0], x1 = x4[1];

			float gsc, gbi, usc, ubi;
			const uint64_t grp = static_cast<uint64_t>((k0 >> kGrpShift) + (lane >> kLaneShift256));
			read_mlx_sb<SB_MODE>(gs_row, gb_row, g_scale_dtype, g_bias_dtype, grp, gsc, gbi);
			read_mlx_sb<SB_MODE>(us_row, ub_row, u_scale_dtype, u_bias_dtype, grp, usc, ubi);

			float gq = 0.0f, uq = 0.0f;
			const float acc_x = mlx_sum_x8(x0, x1);
			mlx_q4_u32_acc_q(gw, x0, x1, gq);
			mlx_q4_u32_acc_q(uw, x0, x1, uq);
			g_sum = fmaf(gsc, gq, fmaf(gbi, acc_x, g_sum));
			u_sum = fmaf(usc, uq, fmaf(ubi, acc_x, u_sum));
		}
	}

	const uint32_t nb             = K >> kGrpShift;
	const uint32_t words_per_g    = G >> 3;
	const uint32_t elems_per_lane = G >> 5;
	for (uint32_t g = (k0 >> kGrpShift); g < nb; g++) {
		float gsc, gbi, usc, ubi;
		read_mlx_sb<SB_MODE>(gs_row, gb_row, g_scale_dtype, g_bias_dtype, static_cast<uint64_t>(g), gsc, gbi);
		read_mlx_sb<SB_MODE>(us_row, ub_row, u_scale_dtype, u_bias_dtype, static_cast<uint64_t>(g), usc, ubi);
		const uint32_t *gwg = gw_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
		const uint32_t *uwg = uw_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
		const float    *xb  = x      + static_cast<uint64_t>(g) * static_cast<uint64_t>(G);

		float gq = 0.0f, uq = 0.0f, acc_x = 0.0f;
		for (uint32_t e = 0u; e < elems_per_lane; e++) {
			const uint32_t i  = e * 32u + lane;
			const uint32_t sh = (i & 7u) * 4u;
			const float    xv = xb[i];
			gq    = fmaf(xv, mlx_u8_to_f32((gwg[i >> 3] >> sh) & 0xFu), gq);
			uq    = fmaf(xv, mlx_u8_to_f32((uwg[i >> 3] >> sh) & 0xFu), uq);
			acc_x += xv;
		}
		g_sum = fmaf(gsc, gq, fmaf(gbi, acc_x, g_sum));
		u_sum = fmaf(usc, uq, fmaf(ubi, acc_x, u_sum));
	}
	g_out = wave32_sum(g_sum);
	u_out = wave32_sum(u_sum);
}

template <uint32_t G, uint32_t SB_MODE>
__device__ __forceinline__ void dot_mlx_3plane_q8_pair_wave32_mode(const float    *x,
								   const uint32_t *gw_row,
								   const uint8_t  *gs_row,
								   const uint8_t  *gb_row,
								   const uint32_t *uw_row,
								   const uint8_t  *us_row,
								   const uint8_t  *ub_row,
								   uint32_t        K,
								   uint32_t        g_scale_dtype,
								   uint32_t        g_bias_dtype,
								   uint32_t        u_scale_dtype,
								   uint32_t        u_bias_dtype,
								   uint32_t        lane,
								   float          &g_out,
								   float          &u_out)
{
	constexpr uint32_t kGrpShift     = (G == 32u) ? 5u : ((G == 64u) ? 6u : 7u);
	constexpr uint32_t kLaneShift256 = (G == 32u) ? 2u : ((G == 64u) ? 3u : 4u);
	float g_sum = 0.0f;
	float u_sum = 0.0f;
	uint32_t k0 = 0u;

	if (((reinterpret_cast<uintptr_t>(gw_row) | reinterpret_cast<uintptr_t>(uw_row)) & 7u) == 0u) {
		for (; k0 + 256u <= K; k0 += 256u) {
			const uint2   gw2 = reinterpret_cast<const uint2 *>(gw_row + (k0 >> 2))[lane];
			const uint2   uw2 = reinterpret_cast<const uint2 *>(uw_row + (k0 >> 2))[lane];
			const float4 *x4  = reinterpret_cast<const float4 *>(x + k0) + (lane << 1);
			const float4  x0  = x4[0], x1 = x4[1];

			float gsc, gbi, usc, ubi;
			const uint64_t grp = static_cast<uint64_t>((k0 >> kGrpShift) + (lane >> kLaneShift256));
			read_mlx_sb<SB_MODE>(gs_row, gb_row, g_scale_dtype, g_bias_dtype, grp, gsc, gbi);
			read_mlx_sb<SB_MODE>(us_row, ub_row, u_scale_dtype, u_bias_dtype, grp, usc, ubi);

			float gq = 0.0f, uq = 0.0f;
			const float acc_x = mlx_sum_x4(x0) + mlx_sum_x4(x1);
			mlx_q8_u32_acc_q(gw2.x, x0, gq);
			mlx_q8_u32_acc_q(gw2.y, x1, gq);
			mlx_q8_u32_acc_q(uw2.x, x0, uq);
			mlx_q8_u32_acc_q(uw2.y, x1, uq);
			g_sum = fmaf(gsc, gq, fmaf(gbi, acc_x, g_sum));
			u_sum = fmaf(usc, uq, fmaf(ubi, acc_x, u_sum));
		}
	}

	const uint32_t nb             = K >> kGrpShift;
	const uint32_t words_per_g    = G >> 2;
	const uint32_t elems_per_lane = G >> 5;
	for (uint32_t g = (k0 >> kGrpShift); g < nb; g++) {
		float gsc, gbi, usc, ubi;
		read_mlx_sb<SB_MODE>(gs_row, gb_row, g_scale_dtype, g_bias_dtype, static_cast<uint64_t>(g), gsc, gbi);
		read_mlx_sb<SB_MODE>(us_row, ub_row, u_scale_dtype, u_bias_dtype, static_cast<uint64_t>(g), usc, ubi);
		const uint32_t *gwg = gw_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
		const uint32_t *uwg = uw_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
		const float    *xb  = x      + static_cast<uint64_t>(g) * static_cast<uint64_t>(G);

		float gq = 0.0f, uq = 0.0f, acc_x = 0.0f;
		for (uint32_t e = 0u; e < elems_per_lane; e++) {
			const uint32_t i  = e * 32u + lane;
			const uint32_t sh = (i & 3u) * 8u;
			const float    xv = xb[i];
			gq    = fmaf(xv, mlx_u8_to_f32((gwg[i >> 2] >> sh) & 0xFFu), gq);
			uq    = fmaf(xv, mlx_u8_to_f32((uwg[i >> 2] >> sh) & 0xFFu), uq);
			acc_x += xv;
		}
		g_sum = fmaf(gsc, gq, fmaf(gbi, acc_x, g_sum));
		u_sum = fmaf(usc, uq, fmaf(ubi, acc_x, u_sum));
	}
	g_out = wave32_sum(g_sum);
	u_out = wave32_sum(u_sum);
}

template <uint32_t G, bool IS_Q8>
__device__ __forceinline__ void dot_mlx_3plane_pair_wave32(const float    *x,
							   const uint32_t *gw_row,
							   const uint8_t  *gs_row,
							   const uint8_t  *gb_row,
							   const uint32_t *uw_row,
							   const uint8_t  *us_row,
							   const uint8_t  *ub_row,
							   uint32_t        K,
							   uint32_t        g_scale_dtype,
							   uint32_t        g_bias_dtype,
							   uint32_t        u_scale_dtype,
							   uint32_t        u_bias_dtype,
							   uint32_t        lane,
							   float          &g_out,
							   float          &u_out)
{
	if (g_scale_dtype == PLANE_BF16 && g_bias_dtype == PLANE_BF16 &&
	    u_scale_dtype == PLANE_BF16 && u_bias_dtype == PLANE_BF16) {
		if constexpr (IS_Q8) {
			dot_mlx_3plane_q8_pair_wave32_mode<G, PLANE_BF16>(
				x, gw_row, gs_row, gb_row, uw_row, us_row, ub_row, K,
				g_scale_dtype, g_bias_dtype, u_scale_dtype, u_bias_dtype, lane, g_out, u_out);
		} else {
			dot_mlx_3plane_q4_pair_wave32_mode<G, PLANE_BF16>(
				x, gw_row, gs_row, gb_row, uw_row, us_row, ub_row, K,
				g_scale_dtype, g_bias_dtype, u_scale_dtype, u_bias_dtype, lane, g_out, u_out);
		}
		return;
	}
	if (g_scale_dtype == PLANE_F16 && g_bias_dtype == PLANE_F16 &&
	    u_scale_dtype == PLANE_F16 && u_bias_dtype == PLANE_F16) {
		if constexpr (IS_Q8) {
			dot_mlx_3plane_q8_pair_wave32_mode<G, PLANE_F16>(
				x, gw_row, gs_row, gb_row, uw_row, us_row, ub_row, K,
				g_scale_dtype, g_bias_dtype, u_scale_dtype, u_bias_dtype, lane, g_out, u_out);
		} else {
			dot_mlx_3plane_q4_pair_wave32_mode<G, PLANE_F16>(
				x, gw_row, gs_row, gb_row, uw_row, us_row, ub_row, K,
				g_scale_dtype, g_bias_dtype, u_scale_dtype, u_bias_dtype, lane, g_out, u_out);
		}
		return;
	}
	if constexpr (IS_Q8) {
		dot_mlx_3plane_q8_pair_wave32_mode<G, 0u>(
			x, gw_row, gs_row, gb_row, uw_row, us_row, ub_row, K,
			g_scale_dtype, g_bias_dtype, u_scale_dtype, u_bias_dtype, lane, g_out, u_out);
	} else {
		dot_mlx_3plane_q4_pair_wave32_mode<G, 0u>(
			x, gw_row, gs_row, gb_row, uw_row, us_row, ub_row, K,
			g_scale_dtype, g_bias_dtype, u_scale_dtype, u_bias_dtype, lane, g_out, u_out);
	}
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
	if (bits == 4u) {
		if (group_size == 32u)
			return dot_mlx_3plane_q4_wave32<32u>(x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
		if (group_size == 64u)
			return dot_mlx_3plane_q4_wave32<64u>(x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
		if (group_size == 128u)
			return dot_mlx_3plane_q4_wave32<128u>(x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
	} else if (bits == 8u) {
		if (group_size == 32u)
			return dot_mlx_3plane_q8_wave32<32u>(x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
		if (group_size == 64u)
			return dot_mlx_3plane_q8_wave32<64u>(x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
		if (group_size == 128u)
			return dot_mlx_3plane_q8_wave32<128u>(x, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
	}
	return 0.0f;
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup_mlx: 3-plane MLX Affine embedding lookup -> FP32 [T, D]    */
/*    Grid: (n_tokens, 1, 1), Block: (256, 1, 1) (8 wave32 warps)             */
/* -------------------------------------------------------------------------- */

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
	if ((bits != 4u && bits != 8u) ||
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
	const uint32_t  nb    = d_model / group_size;

	if (bits == 4u) {
		const uint32_t words_per_g = group_size >> 3;
		for (uint32_t g = warp; g < nb; g += n_warps) {
			const float sc = read_plane_scalar_f32(s_row, scale_dtype, static_cast<uint64_t>(g));
			const float bi = read_plane_scalar_f32(b_row, bias_dtype, static_cast<uint64_t>(g));
			const uint32_t *wg = w_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
			for (uint32_t i = lane; i < group_size; i += 32u) {
				const uint32_t q = (wg[i >> 3] >> ((i & 7u) * 4u)) & 0xFu;
				dst[g * group_size + i] = fmaf(static_cast<float>(q), sc, bi);
			}
		}
	} else {
		const uint32_t words_per_g = group_size >> 2;
		for (uint32_t g = warp; g < nb; g += n_warps) {
			const float sc = read_plane_scalar_f32(s_row, scale_dtype, static_cast<uint64_t>(g));
			const float bi = read_plane_scalar_f32(b_row, bias_dtype, static_cast<uint64_t>(g));
			const uint32_t *wg = w_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
			for (uint32_t i = lane; i < group_size; i += 32u) {
				const uint32_t q = (wg[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu;
				dst[g * group_size + i] = fmaf(static_cast<float>(q), sc, bi);
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 2. matmul_mlx_q{4,8}_g{32,64,128}: 3-plane decode + 8-token tiled prefill  */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 8), 1), Block: (128, 1, 1)          */
/* -------------------------------------------------------------------------- */

template <uint32_t G, bool IS_Q8>
__device__ __forceinline__ void matmul_mlx_3plane_impl(const float    *X,
						       const uint32_t *W_u32,
						       const uint8_t  *scales,
						       const uint8_t  *biases,
						       const float    *bias,
						       float          *Y,
						       uint32_t        n_tokens,
						       uint32_t        K,
						       uint32_t        R,
						       uint32_t        scale_dtype,
						       uint32_t        bias_dtype,
						       uint32_t        w_row_bytes,
						       uint32_t        s_row_bytes,
						       uint32_t        b_row_bytes,
						       uint32_t        has_bias)
{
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
		const float s = IS_Q8
			? dot_mlx_3plane_q8_wave32<G>(xt, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane)
			: dot_mlx_3plane_q4_wave32<G>(xt, w_row, s_row, b_row, K, scale_dtype, bias_dtype, lane);
		if (lane == 0u)
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = s + bv;
		return;
	}

	const uint64_t K64            = static_cast<uint64_t>(K);
	const float   *xbase          = X + static_cast<uint64_t>(t0) * K64;
	const uint32_t nb             = K / G;
	const uint32_t words_per_g    = IS_Q8 ? (G >> 2) : (G >> 3);
	const uint32_t elems_per_lane = G >> 5;

	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t g = 0u; g < nb; g++) {
		const float sc = read_plane_scalar_f32(s_row, scale_dtype, static_cast<uint64_t>(g));
		const float bi = read_plane_scalar_f32(b_row, bias_dtype, static_cast<uint64_t>(g));
		const uint32_t *wg    = w_row + static_cast<uint64_t>(g) * static_cast<uint64_t>(words_per_g);
		const uint64_t  g_off = static_cast<uint64_t>(g) * static_cast<uint64_t>(G);

		if (IS_Q8) {
			for (uint32_t e = 0u; e < elems_per_lane; e++) {
				const uint32_t i = e * 32u + lane;
				const uint32_t q = (wg[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu;
				const float wf = fmaf(sc, static_cast<float>(q), bi);
				const uint64_t idx = g_off + static_cast<uint64_t>(i);
#pragma unroll
				for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
					if (ti < nt)
						sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + idx], wf, sum[ti]);
				}
			}
		} else {
			for (uint32_t e = 0u; e < elems_per_lane; e++) {
				const uint32_t i = e * 32u + lane;
				const uint32_t q = (wg[i >> 3] >> ((i & 7u) * 4u)) & 0xFu;
				const float wf = fmaf(sc, static_cast<float>(q), bi);
				const uint64_t idx = g_off + static_cast<uint64_t>(i);
#pragma unroll
				for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
					if (ti < nt)
						sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + idx], wf, sum[ti]);
				}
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

#define DEFINE_MATMUL_MLX_3PLANE_HIP(NAME, G, IS_Q8)                                \
extern "C" __global__ __launch_bounds__(128) void NAME(const float    *X,           \
						       const uint32_t *W_u32,       \
						       const uint8_t  *scales,      \
						       const uint8_t  *biases,      \
						       const float    *bias,        \
						       float          *Y,           \
						       uint32_t        n_tokens,    \
						       uint32_t        K,           \
						       uint32_t        R,           \
						       uint32_t        scale_dtype, \
						       uint32_t        bias_dtype,  \
						       uint32_t        w_row_bytes, \
						       uint32_t        s_row_bytes, \
						       uint32_t        b_row_bytes, \
						       uint32_t        has_bias)    \
{                                                                                   \
	matmul_mlx_3plane_impl<G, IS_Q8>(X, W_u32, scales, biases, bias, Y,         \
					 n_tokens, K, R, scale_dtype, bias_dtype,   \
					 w_row_bytes, s_row_bytes, b_row_bytes,     \
					 has_bias);                                 \
}

DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q4_g32,  32u,  false)
DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q4_g64,  64u,  false)
DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q4_g128, 128u, false)
DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q8_g32,  32u,  true)
DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q8_g64,  64u,  true)
DEFINE_MATMUL_MLX_3PLANE_HIP(matmul_mlx_q8_g128, 128u, true)

#undef DEFINE_MATMUL_MLX_3PLANE_HIP

/* -------------------------------------------------------------------------- */
/* 2b. matmul_mlx_gate_up_swiglu_q{4,8}_g{32,64,128}: fused dense SwiGLU      */
/*     Grid: (ceil(R / 4), n_tokens, 1), Block: (128, 1, 1)                   */
/* -------------------------------------------------------------------------- */

template <uint32_t G, bool IS_Q8>
__device__ __forceinline__ void matmul_mlx_gate_up_swiglu_impl(const float    *X,
							       const uint32_t *g_w,
							       const uint8_t  *g_s,
							       const uint8_t  *g_b,
							       const uint32_t *u_w,
							       const uint8_t  *u_s,
							       const uint8_t  *u_b,
							       float          *Y,
							       uint32_t        n_tokens,
							       uint32_t        K,
							       uint32_t        R,
							       uint32_t        g_scale_dtype,
							       uint32_t        g_bias_dtype,
							       uint32_t        u_scale_dtype,
							       uint32_t        u_bias_dtype,
							       uint32_t        g_w_row_bytes,
							       uint32_t        g_s_row_bytes,
							       uint32_t        g_b_row_bytes,
							       uint32_t        u_w_row_bytes,
							       uint32_t        u_s_row_bytes,
							       uint32_t        u_b_row_bytes)
{
	const uint32_t n_sg = blockDim.x >> 5;
	const uint32_t sg   = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t r    = blockIdx.x * n_sg + sg;
	const uint32_t t    = blockIdx.y;
	if (r >= R || t >= n_tokens)
		return;

	const uint64_t  r64    = static_cast<uint64_t>(r);
	const float    *xt     = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint32_t *gw_row = g_w + ((r64 * static_cast<uint64_t>(g_w_row_bytes)) >> 2);
	const uint8_t  *gs_row = g_s +   r64 * static_cast<uint64_t>(g_s_row_bytes);
	const uint8_t  *gb_row = g_b +   r64 * static_cast<uint64_t>(g_b_row_bytes);
	const uint32_t *uw_row = u_w + ((r64 * static_cast<uint64_t>(u_w_row_bytes)) >> 2);
	const uint8_t  *us_row = u_s +   r64 * static_cast<uint64_t>(u_s_row_bytes);
	const uint8_t  *ub_row = u_b +   r64 * static_cast<uint64_t>(u_b_row_bytes);

	float g, u;
	dot_mlx_3plane_pair_wave32<G, IS_Q8>(xt, gw_row, gs_row, gb_row, uw_row, us_row, ub_row, K,
					     g_scale_dtype, g_bias_dtype, u_scale_dtype, u_bias_dtype,
					     lane, g, u);
	if (lane == 0u)
		Y[static_cast<uint64_t>(t) * static_cast<uint64_t>(R) + r64] = silu_f32(g) * u;
}

#define DEFINE_MATMUL_MLX_GATE_UP_SWIGLU_HIP(NAME, G, IS_Q8)                             \
extern "C" __global__ __launch_bounds__(128) void NAME(const float    *X,                \
						       const uint32_t *g_w,              \
						       const uint8_t  *g_s,              \
						       const uint8_t  *g_b,              \
						       const uint32_t *u_w,              \
						       const uint8_t  *u_s,              \
						       const uint8_t  *u_b,              \
						       float          *Y,                \
						       uint32_t        n_tokens,         \
						       uint32_t        K,                \
						       uint32_t        R,                \
						       uint32_t        g_scale_dtype,    \
						       uint32_t        g_bias_dtype,     \
						       uint32_t        u_scale_dtype,    \
						       uint32_t        u_bias_dtype,     \
						       uint32_t        g_w_row_bytes,    \
						       uint32_t        g_s_row_bytes,    \
						       uint32_t        g_b_row_bytes,    \
						       uint32_t        u_w_row_bytes,    \
						       uint32_t        u_s_row_bytes,    \
						       uint32_t        u_b_row_bytes)    \
{                                                                                        \
	matmul_mlx_gate_up_swiglu_impl<G, IS_Q8>(X, g_w, g_s, g_b, u_w, u_s, u_b, Y,     \
						 n_tokens, K, R,                         \
						 g_scale_dtype, g_bias_dtype,            \
						 u_scale_dtype, u_bias_dtype,            \
						 g_w_row_bytes, g_s_row_bytes,           \
						 g_b_row_bytes, u_w_row_bytes,           \
						 u_s_row_bytes, u_b_row_bytes);          \
}

DEFINE_MATMUL_MLX_GATE_UP_SWIGLU_HIP(matmul_mlx_gate_up_swiglu_q4_g32,  32u,  false)
DEFINE_MATMUL_MLX_GATE_UP_SWIGLU_HIP(matmul_mlx_gate_up_swiglu_q4_g64,  64u,  false)
DEFINE_MATMUL_MLX_GATE_UP_SWIGLU_HIP(matmul_mlx_gate_up_swiglu_q4_g128, 128u, false)
DEFINE_MATMUL_MLX_GATE_UP_SWIGLU_HIP(matmul_mlx_gate_up_swiglu_q8_g32,  32u,  true)
DEFINE_MATMUL_MLX_GATE_UP_SWIGLU_HIP(matmul_mlx_gate_up_swiglu_q8_g64,  64u,  true)
DEFINE_MATMUL_MLX_GATE_UP_SWIGLU_HIP(matmul_mlx_gate_up_swiglu_q8_g128, 128u, true)

#undef DEFINE_MATMUL_MLX_GATE_UP_SWIGLU_HIP

/* -------------------------------------------------------------------------- */
/* 3. MoE Expert Gate+Up SwiGLU (fused via up_row_offset, split, & mixed)     */
/*    Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)     */
/* -------------------------------------------------------------------------- */

template <uint32_t G, bool IS_Q8>
__device__ __forceinline__ void moe_gate_up_swiglu_mlx_impl(const float    *X,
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

	float g, u;
	dot_mlx_3plane_pair_wave32<G, IS_Q8>(xt, gw_row, gs_row, gb_row, uw_row, us_row, ub_row, d_model,
					     g_scale_dtype, g_bias_dtype, u_scale_dtype, u_bias_dtype,
					     lane, g, u);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + gr] = silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_MLX_HIP(NAME, G, IS_Q8)                                    \
extern "C" __global__ __launch_bounds__(128) void NAME(const float    *X,             \
						       const uint32_t *g_w,           \
						       const uint8_t  *g_s,           \
						       const uint8_t  *g_b,           \
						       const uint32_t *u_w,           \
						       const uint8_t  *u_s,           \
						       const uint8_t  *u_b,           \
						       const int32_t  *expert_ids,    \
						       float          *moe_act,       \
						       uint32_t        n_tokens,      \
						       uint32_t        d_model,       \
						       uint32_t        d_ff_exp,      \
						       uint32_t        top_k,         \
						       uint32_t        exp_start,     \
						       uint32_t        exp_end,       \
						       uint32_t        g_scale_dtype, \
						       uint32_t        g_bias_dtype,  \
						       uint32_t        u_scale_dtype, \
						       uint32_t        u_bias_dtype,  \
						       uint32_t        g_w_row_bytes, \
						       uint32_t        g_s_row_bytes, \
						       uint32_t        g_b_row_bytes, \
						       uint32_t        u_w_row_bytes, \
						       uint32_t        u_s_row_bytes, \
						       uint32_t        u_b_row_bytes, \
						       uint64_t        g_w_exp_stride,\
						       uint64_t        g_s_exp_stride,\
						       uint64_t        g_b_exp_stride,\
						       uint64_t        u_w_exp_stride,\
						       uint64_t        u_s_exp_stride,\
						       uint64_t        u_b_exp_stride,\
						       uint32_t        up_row_offset) \
{                                                                                     \
	moe_gate_up_swiglu_mlx_impl<G, IS_Q8>(X, g_w, g_s, g_b, u_w, u_s, u_b,        \
					      expert_ids, moe_act, n_tokens,          \
					      d_model, d_ff_exp, top_k, exp_start,    \
					      exp_end, g_scale_dtype, g_bias_dtype,   \
					      u_scale_dtype, u_bias_dtype,            \
					      g_w_row_bytes, g_s_row_bytes,           \
					      g_b_row_bytes, u_w_row_bytes,           \
					      u_s_row_bytes, u_b_row_bytes,           \
					      g_w_exp_stride, g_s_exp_stride,         \
					      g_b_exp_stride, u_w_exp_stride,         \
					      u_s_exp_stride, u_b_exp_stride,         \
					      up_row_offset);                         \
}

DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q4_g32,  32u,  false)
DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q4_g64,  64u,  false)
DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q4_g128, 128u, false)
DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q8_g32,  32u,  true)
DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q8_g64,  64u,  true)
DEFINE_MOE_GATE_UP_MLX_HIP(moe_gate_up_swiglu_mlx_q8_g128, 128u, true)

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

template <uint32_t G, bool IS_Q8>
__device__ __forceinline__ void moe_down_weighted_reduce_mlx_impl(const float    *moe_act,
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
								  uint32_t        scale_dtype,
								  uint32_t        bias_dtype,
								  uint32_t        w_row_bytes,
								  uint32_t        s_row_bytes,
								  uint32_t        b_row_bytes,
								  uint64_t        w_exp_stride,
								  uint64_t        s_exp_stride,
								  uint64_t        b_exp_stride)
{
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
		const float dv = IS_Q8
			? dot_mlx_3plane_q8_wave32<G>(act, dw_row, ds_row, db_row, d_ff_exp, scale_dtype, bias_dtype, lane)
			: dot_mlx_3plane_q4_wave32<G>(act, dw_row, ds_row, db_row, d_ff_exp, scale_dtype, bias_dtype, lane);
		acc = fmaf(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + r64] = acc;
}

#define DEFINE_MOE_DOWN_MLX_HIP(NAME, G, IS_Q8)                                       \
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
						       uint32_t        scale_dtype,   \
						       uint32_t        bias_dtype,    \
						       uint32_t        w_row_bytes,   \
						       uint32_t        s_row_bytes,   \
						       uint32_t        b_row_bytes,   \
						       uint64_t        w_exp_stride,  \
						       uint64_t        s_exp_stride,  \
						       uint64_t        b_exp_stride)  \
{                                                                                     \
	moe_down_weighted_reduce_mlx_impl<G, IS_Q8>(moe_act, d_w, d_s, d_b,           \
						    expert_ids, expert_weights, out,  \
						    n_tokens, d_model, d_ff_exp,      \
						    top_k, exp_start, exp_end,        \
						    scale_dtype, bias_dtype,          \
						    w_row_bytes, s_row_bytes,         \
						    b_row_bytes, w_exp_stride,        \
						    s_exp_stride, b_exp_stride);      \
}

DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q4_g32,  32u,  false)
DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q4_g64,  64u,  false)
DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q4_g128, 128u, false)
DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q8_g32,  32u,  true)
DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q8_g64,  64u,  true)
DEFINE_MOE_DOWN_MLX_HIP(moe_down_weighted_reduce_mlx_q8_g128, 128u, true)

#undef DEFINE_MOE_DOWN_MLX_HIP

/* -------------------------------------------------------------------------- */
/* 5. Matrix-core (WMMA) dense GEMM + token-grouped MoE kernels (6 variants)  */
/*    matmul_mlx_q{4,8}_g{32,64,128}_wmma,                                    */
/*    moe_grouped_gate_up_swiglu_mlx_q{4,8}_g{32,64,128}_wmma and             */
/*    moe_grouped_down_mlx_q{4,8}_g{32,64,128}_wmma on 64 x 64 x 32 tiles     */
/*    (128 threads = 4 wave32s). Weights decode as scale * q + bias into f16  */
/*    LDS tiles feeding v_wmma_f32_16x16x16_f16 with FP32 accumulation.       */
/* -------------------------------------------------------------------------- */

/*
 * Stage B[n0 .. n0 + 64) x [k0, k0 + 32) of one MLX Affine matrix as sh_B[64][WMMA_LDS] (f16).
 * Thread (row = tid >> 1, kh = tid & 1) decodes elements [k0 + 16 * kh, +16) of weight row
 * row_off + n0 + row: w = scale[g] * q + bias[g], g = k / G. G is a multiple of 32 and K % G == 0,
 * so a BK step never straddles a group. Rows >= n_valid are zero.
 */
template <uint32_t G, bool IS_Q8>
__device__ __forceinline__ void mlx_wmma_load_b_tile(gpu_f16        *sh_B,
						     const uint32_t *w_u32,
						     const uint8_t  *scales,
						     const uint8_t  *biases,
						     uint32_t        w_row_bytes,
						     uint32_t        s_row_bytes,
						     uint32_t        b_row_bytes,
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
	gpu_f16       *dst = sh_B + row * WMMA_LDS + kh * 16u;
	const uint32_t n   = n0 + row;
	const uint32_t kb  = k0 + kh * 16u;
	if (n >= n_valid || kb >= K) {
		wmma_zero16<gpu_f16>(dst);
		return;
	}
	const uint64_t  nr = static_cast<uint64_t>(n) + static_cast<uint64_t>(row_off);
	const uint32_t *wr = w_u32 + ((nr * static_cast<uint64_t>(w_row_bytes)) >> 2);
	const float     sc = read_plane_scalar_f32(scales + nr * static_cast<uint64_t>(s_row_bytes),
						   scale_dtype, static_cast<uint64_t>(kb / G));
	const float     bi = read_plane_scalar_f32(biases + nr * static_cast<uint64_t>(b_row_bytes),
						   bias_dtype, static_cast<uint64_t>(kb / G));
	float v[16];
	if (IS_Q8) {
		const uint32_t *wp = wr + (kb >> 2);
#pragma unroll
		for (uint32_t j = 0u; j < 4u; j++) {
			const uint32_t wd = wp[j];
#pragma unroll
			for (uint32_t b = 0u; b < 4u; b++)
				v[4u * j + b] = fmaf(sc, static_cast<float>((wd >> (8u * b)) & 0xFFu), bi);
		}
	} else {
		const uint32_t *wp = wr + (kb >> 3);
#pragma unroll
		for (uint32_t j = 0u; j < 2u; j++) {
			const uint32_t wd = wp[j];
#pragma unroll
			for (uint32_t b = 0u; b < 8u; b++)
				v[8u * j + b] = fmaf(sc, static_cast<float>((wd >> (4u * b)) & 0xFu), bi);
		}
	}
	wmma_store_f32x16<gpu_f16>(dst, v);
}

template <uint32_t G, bool IS_Q8>
__device__ __forceinline__ void matmul_mlx_wmma_impl(const float    *X,
						     const uint32_t *W_u32,
						     const uint8_t  *scales,
						     const uint8_t  *biases,
						     const float    *bias,
						     float          *Y,
						     uint32_t        n_tokens,
						     uint32_t        K,
						     uint32_t        R,
						     uint32_t        scale_dtype,
						     uint32_t        bias_dtype,
						     uint32_t        w_row_bytes,
						     uint32_t        s_row_bytes,
						     uint32_t        b_row_bytes,
						     uint32_t        has_bias)
{
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;
	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;
	hip_wmma_gemm_block<gpu_f16>(X + static_cast<uint64_t>(m0) * K, rows_valid, K,
				     Y + static_cast<uint64_t>(m0) * R, R, bias, has_bias, n0, R,
				     [&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
					      mlx_wmma_load_b_tile<G, IS_Q8>(
						      sh_B, W_u32, scales, biases, w_row_bytes,
						      s_row_bytes, b_row_bytes, scale_dtype, bias_dtype,
						      0u, n0, R, k0, K, tid);
				      });
}

template <uint32_t G, bool IS_Q8>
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
			mlx_wmma_load_b_tile<G, IS_Q8>(sh_B, gw, gs, gb, g_w_row_bytes,
						       g_s_row_bytes, g_b_row_bytes, g_scale_dtype,
						       g_bias_dtype, 0u, n0, d_ff_exp, k0, d_model,
						       tid);
		},
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			mlx_wmma_load_b_tile<G, IS_Q8>(sh_B, uw, us, ub, u_w_row_bytes, u_s_row_bytes,
						       u_b_row_bytes, u_scale_dtype, u_bias_dtype,
						       up_row_offset, n0, d_ff_exp, k0, d_model, tid);
		});
}

template <uint32_t G, bool IS_Q8>
__device__ __forceinline__ void moe_grouped_down_mlx_wmma_impl(const float      *sorted_act,
							       const uint32_t   *d_w,
							       const uint8_t    *d_s,
							       const uint8_t    *d_b,
							       const HipMoeTile *tile_map,
							       const uint32_t   *tile_count,
							       float            *sorted_out,
							       uint32_t          d_ff_exp,
							       uint32_t          d_model,
							       uint32_t          scale_dtype,
							       uint32_t          bias_dtype,
							       uint32_t          w_row_bytes,
							       uint32_t          s_row_bytes,
							       uint32_t          b_row_bytes,
							       uint64_t          w_exp_stride,
							       uint64_t          s_exp_stride,
							       uint64_t          b_exp_stride)
{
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
		sorted_out + static_cast<uint64_t>(tile.m_start) * d_model, d_model, nullptr, 0u, n0,
		d_model,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			mlx_wmma_load_b_tile<G, IS_Q8>(sh_B, dw, ds, db, w_row_bytes, s_row_bytes,
						       b_row_bytes, scale_dtype, bias_dtype, 0u,
						       n0, d_model, k0, d_ff_exp, tid);
		});
}

#define DEFINE_MLX_WMMA_HIP(VARIANT, G, IS_Q8)                                              \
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
	uint32_t        scale_dtype,                                                        \
	uint32_t        bias_dtype,                                                         \
	uint32_t        w_row_bytes,                                                        \
	uint32_t        s_row_bytes,                                                        \
	uint32_t        b_row_bytes,                                                        \
	uint32_t        has_bias)                                                           \
{                                                                                           \
	matmul_mlx_wmma_impl<G, IS_Q8>(X, W_u32, scales, biases, bias, Y, n_tokens, K, R,   \
				       scale_dtype, bias_dtype, w_row_bytes, s_row_bytes,   \
				       b_row_bytes, has_bias);                              \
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
	moe_grouped_gate_up_mlx_wmma_impl<G, IS_Q8>(                                        \
		sorted_x, g_w, g_s, g_b, u_w, u_s, u_b, tile_map, tile_count, sorted_act,   \
		d_model, d_ff_exp, g_scale_dtype, g_bias_dtype, u_scale_dtype, u_bias_dtype, \
		g_w_row_bytes, g_s_row_bytes, g_b_row_bytes, u_w_row_bytes, u_s_row_bytes,  \
		u_b_row_bytes, g_w_exp_stride, g_s_exp_stride, g_b_exp_stride,              \
		u_w_exp_stride, u_s_exp_stride, u_b_exp_stride, up_row_offset);             \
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
				      uint32_t          scale_dtype,                        \
				      uint32_t          bias_dtype,                         \
				      uint32_t          w_row_bytes,                        \
				      uint32_t          s_row_bytes,                        \
				      uint32_t          b_row_bytes,                        \
				      uint64_t          w_exp_stride,                       \
				      uint64_t          s_exp_stride,                       \
				      uint64_t          b_exp_stride)                       \
{                                                                                           \
	moe_grouped_down_mlx_wmma_impl<G, IS_Q8>(                                           \
		sorted_act, d_w, d_s, d_b, tile_map, tile_count, sorted_out, d_ff_exp,      \
		d_model, scale_dtype, bias_dtype, w_row_bytes, s_row_bytes, b_row_bytes,    \
		w_exp_stride, s_exp_stride, b_exp_stride);                                  \
}

DEFINE_MLX_WMMA_HIP(q4_g32,  32u,  false)
DEFINE_MLX_WMMA_HIP(q4_g64,  64u,  false)
DEFINE_MLX_WMMA_HIP(q4_g128, 128u, false)
DEFINE_MLX_WMMA_HIP(q8_g32,  32u,  true)
DEFINE_MLX_WMMA_HIP(q8_g64,  64u,  true)
DEFINE_MLX_WMMA_HIP(q8_g128, 128u, true)

#undef DEFINE_MLX_WMMA_HIP

#endif /* CINDER_QUANT_MLX_HIP */
