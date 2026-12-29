/*
 * Cinder: engine/kernels/quant_fp4.hip
 *
 * Native zero-copy 2-4 plane FP4 E2M1 HIP 7 kernels for AMD R9700 (gfx1201, Wave32):
 *   Reads raw safetensors planes directly without CPU repacking:
 *     - plane 0: W      (const uint8_t *) RowMajor packed E2M1 nibbles [R, K/2]
 *                       (low nibble = even col, high nibble = odd col)
 *     - plane 1: scales (const uint8_t *) Tiled2D(tile_r=1, tile_k=16|32):
 *                       * NVFP4 (block-16): OCP FP8 E4M3FN [R, K/16]
 *                       * MXFP4 (block-32): OCP E8M0 [R, K/32]
 *     - plane 2 (optional, FP4_FLAG_HAS_GLOBAL_SCALE): F32 weight_scale_2 scalar [1] or [E]
 *   Provides 8 extern "C" kernels:
 *     - embed_lookup_fp4
 *     - matmul_fp4_gemv
 *     - matmul_fp4_wmma
 *     - moe_gate_up_swiglu_fp4
 *     - moe_down_weighted_reduce_fp4
 *     - moe_grouped_gate_up_swiglu_fp4_wmma
 *     - moe_grouped_down_fp4_wmma
 *     - matmul_fp4_blocks
 */
#ifndef CINDER_QUANT_FP4_HIP
#define CINDER_QUANT_FP4_HIP

#include "hip/core/hip_common.hip"

static constexpr uint32_t FP4_FLAG_MXFP4            = 1u << 0;
static constexpr uint32_t FP4_FLAG_HAS_GLOBAL_SCALE = 1u << 1;

/* Exact 16-entry OCP/NV FP4 E2M1 lookup table (sign bit 3, 2-bit exp bias 1, 1-bit mantissa). */
__device__ static constexpr float kFp4E2M1Lut[16] = {
	 0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
	-0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

/* -------------------------------------------------------------------------- */
/* Bit-exact E2M1 / OCP FP8 E4M3FN / OCP E8M0 decoders                        */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ float fp4_e2m1_decode(uint8_t nibble)
{
	return kFp4E2M1Lut[nibble & 0x0Fu];
}

__device__ __forceinline__ float fp4_f8e4m3_to_f32(uint8_t b)
{
	const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
	const uint32_t e = static_cast<uint32_t>((b >> 3) & 0x0Fu);
	const uint32_t m = static_cast<uint32_t>(b & 0x07u);
	if (e == 0u) {
		const float val = static_cast<float>(m) * (1.0f / 512.0f);
		return (s != 0u) ? -val : val;
	}
	if (e == 15u && m == 7u)
		return __uint_as_float(s | 0x7FC00000u);
	return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float fp4_e8m0_to_f32(uint8_t e)
{
	return e8m0_to_f32(e);
}

__device__ __forceinline__ float fp4_load_block_scale(uint8_t sb, uint32_t is_mxfp4, float gscale)
{
	return (is_mxfp4 != 0u) ? fp4_e8m0_to_f32(sb) : (fp4_f8e4m3_to_f32(sb) * gscale);
}

__device__ __forceinline__ float fp4_load_expert_gscale(const uint8_t *gscale_buf,
							uint32_t       has_global_scale,
							uint64_t       gscale_exp_stride,
							uint64_t       local_exp)
{
	if (has_global_scale == 0u)
		return 1.0f;
	const uint8_t *p = gscale_buf + local_exp * gscale_exp_stride;
	float          v = 0.0f;
	gpu_memcpy(&v, p, sizeof(v));
	return v;
}

/* -------------------------------------------------------------------------- */
/* Wave32 FP4 row dot product (uses hip_common.hip warp_sum_32)               */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ float dot_fp4_wave32(const float   *x,
						const uint8_t *w_row,
						const uint8_t *s_row,
						uint32_t       K,
						uint32_t       is_mxfp4,
						float          gscale,
						uint32_t       lane)
{
	float acc = 0.0f;
	/* When w_row is 4-byte aligned and K >= 256 (n4 >= 32), each lane reads one uint32_t
	 * (8 consecutive elements inside one 16- or 32-element scale block) per iteration. */
	if (((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) && K >= 256u) {
		const uint32_t  n4  = K >> 3;
		const uint32_t *w32 = reinterpret_cast<const uint32_t *>(w_row);
		for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
			const uint32_t word = w32[i4];
			const uint32_t blk  = (is_mxfp4 != 0u) ? (i4 >> 2) : (i4 >> 1);
			const float    sc   = fp4_load_block_scale(s_row[blk], is_mxfp4, gscale);
			const float   *xk   = x + (static_cast<uint64_t>(i4) << 3);
			float          bsum = 0.0f;
			bsum = fmaf(xk[0], fp4_e2m1_decode(static_cast<uint8_t>(word & 0x0Fu)), bsum);
			bsum = fmaf(xk[1], fp4_e2m1_decode(static_cast<uint8_t>((word >> 4) & 0x0Fu)), bsum);
			bsum = fmaf(xk[2], fp4_e2m1_decode(static_cast<uint8_t>((word >> 8) & 0x0Fu)), bsum);
			bsum = fmaf(xk[3], fp4_e2m1_decode(static_cast<uint8_t>((word >> 12) & 0x0Fu)), bsum);
			bsum = fmaf(xk[4], fp4_e2m1_decode(static_cast<uint8_t>((word >> 16) & 0x0Fu)), bsum);
			bsum = fmaf(xk[5], fp4_e2m1_decode(static_cast<uint8_t>((word >> 20) & 0x0Fu)), bsum);
			bsum = fmaf(xk[6], fp4_e2m1_decode(static_cast<uint8_t>((word >> 24) & 0x0Fu)), bsum);
			bsum = fmaf(xk[7], fp4_e2m1_decode(static_cast<uint8_t>((word >> 28) & 0x0Fu)), bsum);
			acc  = fmaf(sc, bsum, acc);
		}
	} else {
		const uint32_t n_bytes = K >> 1;
		for (uint32_t b = lane; b < n_bytes; b += 32u) {
			const uint8_t  byte = w_row[b];
			const uint32_t blk  = (is_mxfp4 != 0u) ? (b >> 4) : (b >> 3);
			const float    sc   = fp4_load_block_scale(s_row[blk], is_mxfp4, gscale);
			const uint64_t col  = static_cast<uint64_t>(b) << 1;
			const float    bsum = fmaf(x[col], fp4_e2m1_decode(byte & 0x0Fu),
						   x[col + 1u] * fp4_e2m1_decode(byte >> 4));
			acc = fmaf(sc, bsum, acc);
		}
	}
	return warp_sum_32(acc);
}

/* -------------------------------------------------------------------------- */
/* 0. embed_lookup_fp4: 2-3 plane FP4 embedding lookup -> FP32 [T, D]         */
/*    Grid: (n_tokens, 1, 1), Block: (256, 1, 1)                              */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void embed_lookup_fp4(
	const uint8_t *W,
	const uint8_t *scales,
	const uint8_t *g_scale,
	const int32_t *token_ids,
	float         *out,
	uint32_t       n_tokens,
	uint32_t       d_model,
	uint32_t       vocab_size,
	uint32_t       w_row_bytes,
	uint32_t       s_row_bytes,
	uint32_t       flags,
	int32_t        single_tok_id)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	if (tgid >= n_tokens)
		return;

	float *dst = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(d_model);
	const int32_t raw_tok = (single_tok_id >= 0) ? single_tok_id : token_ids[tgid];
	if (raw_tok < 0 || static_cast<uint32_t>(raw_tok) >= vocab_size) {
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = 0.0f;
		return;
	}

	const uint64_t tok      = static_cast<uint64_t>(raw_tok);
	const uint8_t *w_row    = W + tok * static_cast<uint64_t>(w_row_bytes);
	const uint8_t *s_row    = scales + tok * static_cast<uint64_t>(s_row_bytes);
	const uint32_t is_mxfp4 = ((flags & FP4_FLAG_MXFP4) != 0u) ? 1u : 0u;
	float          gscale   = 1.0f;
	if (is_mxfp4 == 0u && (flags & FP4_FLAG_HAS_GLOBAL_SCALE) != 0u)
		gpu_memcpy(&gscale, g_scale, sizeof(gscale));

	const uint32_t n_bytes = d_model >> 1;
	for (uint32_t b = tid; b < n_bytes; b += tg_size) {
		const uint8_t  byte = w_row[b];
		const uint32_t blk  = (is_mxfp4 != 0u) ? (b >> 4) : (b >> 3);
		const float    sc   = fp4_load_block_scale(s_row[blk], is_mxfp4, gscale);
		const uint32_t col  = b << 1;
		dst[col]      = fp4_e2m1_decode(byte & 0x0Fu) * sc;
		dst[col + 1u] = fp4_e2m1_decode(byte >> 4) * sc;
	}
}

/* -------------------------------------------------------------------------- */
/* 1. matmul_fp4_gemv: Wave32 dense GEMV (4 rows per workgroup)               */
/*    Grid: (ceil(R / 4), n_tokens, 1), Block: (128, 1, 1)                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_fp4_gemv(
	const float   *X,
	const uint8_t *W,
	const uint8_t *scales,
	const float   *global_scale,
	const float   *bias,
	float         *Y,
	uint32_t       n_tokens,
	uint32_t       K,
	uint32_t       R,
	uint32_t       w_row_bytes,
	uint32_t       s_row_bytes,
	uint32_t       flags,
	uint32_t       has_bias)
{
	const uint32_t n_sg = blockDim.x >> 5;
	const uint32_t sg   = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t r    = blockIdx.x * n_sg + sg;
	const uint32_t t    = blockIdx.y;
	if (r >= R || t >= n_tokens)
		return;

	const uint32_t is_mx  = (flags & FP4_FLAG_MXFP4) != 0u ? 1u : 0u;
	const float    gscale = ((flags & FP4_FLAG_HAS_GLOBAL_SCALE) != 0u) ? global_scale[0] : 1.0f;
	const float   *xt     = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint8_t *w_row  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(w_row_bytes);
	const uint8_t *s_row  = scales + static_cast<uint64_t>(r) * static_cast<uint64_t>(s_row_bytes);
	const float    dot    = dot_fp4_wave32(xt, w_row, s_row, K, is_mx, gscale, lane);
	if (lane == 0u) {
		const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
		Y[static_cast<uint64_t>(t) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = dot + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. Matrix-core (WMMA f16) tile decoder & matmul_fp4_wmma                   */
/*    Grid: (ceil(R / 64), ceil(n_tokens / 64), 1), Block: (128, 1, 1)        */
/* -------------------------------------------------------------------------- */

/*
 * Decode B[n0 .. n0 + 64) x [k0, k0 + 32) from native FP4 into _Float16 LDS tile
 * sh_B[64][WMMA_LDS]. Thread (row = tid >> 1, kh = tid & 1) decodes 16 contiguous elements
 * [k0 + 16 * kh, +16) of weight row (row_off + n0 + row), which always lie inside one single
 * NVFP4 (block-16) or MXFP4 (block-32) scale block.
 */
__device__ __forceinline__ void fp4_wmma_load_b_tile_f16(gpu_f16       *sh_B,
							 const uint8_t *W,
							 const uint8_t *scales,
							 uint32_t       w_row_bytes,
							 uint32_t       s_row_bytes,
							 uint32_t       is_mxfp4,
							 float          gscale,
							 uint32_t       row_off,
							 uint32_t       n0,
							 uint32_t       n_valid,
							 uint32_t       k0,
							 uint32_t       K,
							 uint32_t       tid)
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

	const uint64_t wrow = static_cast<uint64_t>(n + row_off);
	const uint8_t *wp   = W + wrow * static_cast<uint64_t>(w_row_bytes) + (static_cast<uint64_t>(kb) >> 1);
	const uint32_t blk  = (is_mxfp4 != 0u) ? (kb >> 5) : (kb >> 4);
	const uint8_t  sb   = scales[wrow * static_cast<uint64_t>(s_row_bytes) + static_cast<uint64_t>(blk)];
	const float    sc   = fp4_load_block_scale(sb, is_mxfp4, gscale);

	uint32_t pk[8];
#pragma unroll
	for (uint32_t j = 0u; j < 8u; j++) {
		const uint8_t byte = wp[j];
		const float   v0   = fp4_e2m1_decode(byte & 0x0Fu) * sc;
		const float   v1   = fp4_e2m1_decode(byte >> 4) * sc;
		pk[j]              = wmma_pack2<gpu_f16>(v0, v1);
	}
	wmma_store_pk16<gpu_f16>(dst, pk);
}

extern "C" __global__ __launch_bounds__(128) void matmul_fp4_wmma(
	const float   *X,
	const uint8_t *W,
	const uint8_t *scales,
	const float   *global_scale,
	const float   *bias,
	float         *Y,
	uint32_t       n_tokens,
	uint32_t       K,
	uint32_t       R,
	uint32_t       w_row_bytes,
	uint32_t       s_row_bytes,
	uint32_t       flags,
	uint32_t       has_bias)
{
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;

	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;
	const uint32_t is_mx      = (flags & FP4_FLAG_MXFP4) != 0u ? 1u : 0u;
	const float    gscale     = ((flags & FP4_FLAG_HAS_GLOBAL_SCALE) != 0u) ? global_scale[0] : 1.0f;

	hip_wmma_gemm_block<gpu_f16>(
		X + static_cast<uint64_t>(m0) * static_cast<uint64_t>(K),
		rows_valid, K,
		Y + static_cast<uint64_t>(m0) * static_cast<uint64_t>(R), R,
		bias, has_bias, n0, R,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			fp4_wmma_load_b_tile_f16(sh_B, W, scales, w_row_bytes, s_row_bytes,
						 is_mx, gscale, 0u, n0, R, k0, K, tid);
		});
}

/* -------------------------------------------------------------------------- */
/* 3. moe_gate_up_swiglu_fp4: separate or fused FP4 MoE Gate+Up SwiGLU        */
/*    Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)     */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_gate_up_swiglu_fp4(
	const float   *X,
	const uint8_t *g_w,
	const uint8_t *g_s,
	const uint8_t *g_gs,
	const uint8_t *u_w,
	const uint8_t *u_s,
	const uint8_t *u_gs,
	const int32_t *expert_ids,
	float         *moe_act,
	uint32_t       n_tokens,
	uint32_t       d_model,
	uint32_t       d_ff_exp,
	uint32_t       top_k,
	uint32_t       exp_start,
	uint32_t       exp_end,
	uint32_t       fused_gate_up,
	uint32_t       g_w_row_bytes,
	uint32_t       g_s_row_bytes,
	uint32_t       g_flags,
	uint32_t       u_w_row_bytes,
	uint32_t       u_s_row_bytes,
	uint32_t       u_flags,
	uint64_t       g_w_exp_stride,
	uint64_t       g_s_exp_stride,
	uint64_t       g_gs_exp_stride,
	uint64_t       u_w_exp_stride,
	uint64_t       u_s_exp_stride,
	uint64_t       u_gs_exp_stride)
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
	const uint32_t ur = (fused_gate_up != 0u) ? (r + d_ff_exp) : r;
	const float   *xt = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);

	const uint32_t g_is_mx = (g_flags & FP4_FLAG_MXFP4) != 0u ? 1u : 0u;
	const uint32_t u_is_mx = (u_flags & FP4_FLAG_MXFP4) != 0u ? 1u : 0u;
	const float    g_gsc   = fp4_load_expert_gscale(g_gs, g_flags & FP4_FLAG_HAS_GLOBAL_SCALE,
							g_gs_exp_stride, le);
	const float    u_gsc   = fp4_load_expert_gscale(u_gs, u_flags & FP4_FLAG_HAS_GLOBAL_SCALE,
							u_gs_exp_stride, le);

	const uint8_t *gw_row = g_w + le * g_w_exp_stride +
				static_cast<uint64_t>(r) * static_cast<uint64_t>(g_w_row_bytes);
	const uint8_t *gs_row = g_s + le * g_s_exp_stride +
				static_cast<uint64_t>(r) * static_cast<uint64_t>(g_s_row_bytes);
	const uint8_t *uw_row = u_w + le * u_w_exp_stride +
				static_cast<uint64_t>(ur) * static_cast<uint64_t>(u_w_row_bytes);
	const uint8_t *us_row = u_s + le * u_s_exp_stride +
				static_cast<uint64_t>(ur) * static_cast<uint64_t>(u_s_row_bytes);

	const float g = dot_fp4_wave32(xt, gw_row, gs_row, d_model, g_is_mx, g_gsc, lane);
	const float u = dot_fp4_wave32(xt, uw_row, us_row, d_model, u_is_mx, u_gsc, lane);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) +
			static_cast<uint64_t>(r)] = silu_f32(g) * u;
}

/* -------------------------------------------------------------------------- */
/* 4. moe_down_weighted_reduce_fp4: FP4 MoE Down + Weighted Reduce            */
/*    Grid: (ceil(d_model / 4), n_tokens, 1), Block: (128, 1, 1)              */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_down_weighted_reduce_fp4(
	const float   *moe_act,
	const uint8_t *d_w,
	const uint8_t *d_s,
	const uint8_t *d_gs,
	const int32_t *expert_ids,
	const float   *expert_weights,
	float         *out,
	uint32_t       n_tokens,
	uint32_t       d_model,
	uint32_t       d_ff_exp,
	uint32_t       top_k,
	uint32_t       exp_start,
	uint32_t       exp_end,
	uint32_t       w_row_bytes,
	uint32_t       s_row_bytes,
	uint32_t       flags,
	uint64_t       w_exp_stride,
	uint64_t       s_exp_stride,
	uint64_t       gs_exp_stride)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t       = blockIdx.y;
	if (r >= d_model || t >= n_tokens)
		return;

	const uint32_t is_mx = (flags & FP4_FLAG_MXFP4) != 0u ? 1u : 0u;
	const uint32_t has_g = (flags & FP4_FLAG_HAS_GLOBAL_SCALE) != 0u ? 1u : 0u;
	const uint64_t r64   = static_cast<uint64_t>(r);
	float          acc   = 0.0f;
	for (uint32_t s = 0u; s < top_k; s++) {
		const uint64_t tk  = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k) +
				     static_cast<uint64_t>(s);
		const int32_t  eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue;
		const uint64_t le     = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
		const float   *act    = moe_act + tk * static_cast<uint64_t>(d_ff_exp);
		const uint8_t *dw_row = d_w + le * w_exp_stride + r64 * static_cast<uint64_t>(w_row_bytes);
		const uint8_t *ds_row = d_s + le * s_exp_stride + r64 * static_cast<uint64_t>(s_row_bytes);
		const float    gsc    = fp4_load_expert_gscale(d_gs, has_g, gs_exp_stride, le);
		const float    dv     = dot_fp4_wave32(act, dw_row, ds_row, d_ff_exp, is_mx, gsc, lane);
		acc = fmaf(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + r64] = acc;
}

/* -------------------------------------------------------------------------- */
/* 5. moe_grouped_gate_up_swiglu_fp4_wmma: token-grouped MoE Gate+Up WMMA     */
/*    Grid: (ceil(d_ff_exp / 64), max_tiles, 1), Block: (128, 1, 1)           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_grouped_gate_up_swiglu_fp4_wmma(
	const float      *sorted_x,
	const uint8_t    *g_w,
	const uint8_t    *g_s,
	const uint8_t    *g_gs,
	const uint8_t    *u_w,
	const uint8_t    *u_s,
	const uint8_t    *u_gs,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *sorted_act,
	uint32_t          d_model,
	uint32_t          d_ff_exp,
	uint32_t          fused_gate_up,
	uint32_t          g_w_row_bytes,
	uint32_t          g_s_row_bytes,
	uint32_t          g_flags,
	uint32_t          u_w_row_bytes,
	uint32_t          u_s_row_bytes,
	uint32_t          u_flags,
	uint64_t          g_w_exp_stride,
	uint64_t          g_s_exp_stride,
	uint64_t          g_gs_exp_stride,
	uint64_t          u_w_exp_stride,
	uint64_t          u_s_exp_stride,
	uint64_t          u_gs_exp_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_ff_exp)
		return;

	const uint64_t le        = static_cast<uint64_t>(tile.local_exp);
	const uint8_t *gw        = g_w + le * g_w_exp_stride;
	const uint8_t *gs        = g_s + le * g_s_exp_stride;
	const uint8_t *uw        = u_w + le * u_w_exp_stride;
	const uint8_t *us        = u_s + le * u_s_exp_stride;
	const uint32_t u_row_off = (fused_gate_up != 0u) ? d_ff_exp : 0u;
	const uint32_t g_is_mx   = (g_flags & FP4_FLAG_MXFP4) != 0u ? 1u : 0u;
	const uint32_t u_is_mx   = (u_flags & FP4_FLAG_MXFP4) != 0u ? 1u : 0u;
	const float    g_gsc     = fp4_load_expert_gscale(g_gs, g_flags & FP4_FLAG_HAS_GLOBAL_SCALE,
							  g_gs_exp_stride, le);
	const float    u_gsc     = fp4_load_expert_gscale(u_gs, u_flags & FP4_FLAG_HAS_GLOBAL_SCALE,
							  u_gs_exp_stride, le);

	hip_wmma_gemm2_swiglu_block<gpu_f16>(
		sorted_x + static_cast<uint64_t>(tile.m_start) * static_cast<uint64_t>(d_model),
		tile.m_len, d_model,
		sorted_act + static_cast<uint64_t>(tile.m_start) * static_cast<uint64_t>(d_ff_exp),
		d_ff_exp, n0, d_ff_exp,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			fp4_wmma_load_b_tile_f16(sh_B, gw, gs, g_w_row_bytes, g_s_row_bytes,
						 g_is_mx, g_gsc, 0u, n0, d_ff_exp, k0, d_model, tid);
		},
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			fp4_wmma_load_b_tile_f16(sh_B, uw, us, u_w_row_bytes, u_s_row_bytes,
						 u_is_mx, u_gsc, u_row_off, n0, d_ff_exp, k0, d_model, tid);
		});
}

/* -------------------------------------------------------------------------- */
/* 6. moe_grouped_down_fp4_wmma: token-grouped MoE Down WMMA                  */
/*    Grid: (ceil(d_model / 64), max_tiles, 1), Block: (128, 1, 1)            */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_grouped_down_fp4_wmma(
	const float      *sorted_act,
	const uint8_t    *d_w,
	const uint8_t    *d_s,
	const uint8_t    *d_gs,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *sorted_out,
	uint32_t          d_ff_exp,
	uint32_t          d_model,
	uint32_t          w_row_bytes,
	uint32_t          s_row_bytes,
	uint32_t          flags,
	uint64_t          w_exp_stride,
	uint64_t          s_exp_stride,
	uint64_t          gs_exp_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_model)
		return;

	const uint64_t le    = static_cast<uint64_t>(tile.local_exp);
	const uint8_t *dw    = d_w + le * w_exp_stride;
	const uint8_t *ds    = d_s + le * s_exp_stride;
	const uint32_t is_mx = (flags & FP4_FLAG_MXFP4) != 0u ? 1u : 0u;
	const float    gsc   = fp4_load_expert_gscale(d_gs, flags & FP4_FLAG_HAS_GLOBAL_SCALE,
						      gs_exp_stride, le);

	hip_wmma_gemm_block<gpu_f16>(
		sorted_act + static_cast<uint64_t>(tile.m_start) * static_cast<uint64_t>(d_ff_exp),
		tile.m_len, d_ff_exp,
		sorted_out + static_cast<uint64_t>(tile.m_start) * static_cast<uint64_t>(d_model),
		d_model, nullptr, 0u, n0, d_model,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			fp4_wmma_load_b_tile_f16(sh_B, dw, ds, w_row_bytes, s_row_bytes,
						 is_mx, gsc, 0u, n0, d_model, k0, d_ff_exp, tid);
		});
}


/* -------------------------------------------------------------------------- */
/* Sparse-block exact GEMV for HeadScreen exact verification                  */
/*   Grid: (grid_blocks * 32, n_tokens, 1), Block: (128, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_fp4_blocks(
	const float    *X,
	const uint8_t  *W,
	const uint8_t  *scales,
	const float    *global_scale,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        w_row_bytes,
	uint32_t        s_row_bytes,
	uint32_t        flags,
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

	const uint32_t is_mx  = (flags & FP4_FLAG_MXFP4) != 0u ? 1u : 0u;
	const float    gscale = ((flags & FP4_FLAG_HAS_GLOBAL_SCALE) != 0u) ? global_scale[0] : 1.0f;
	const float   *xt     = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint8_t *w_row  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(w_row_bytes);
	const uint8_t *s_row  = scales + static_cast<uint64_t>(r) * static_cast<uint64_t>(s_row_bytes);
	const float    dot    = dot_fp4_wave32(xt, w_row, s_row, K, is_mx, gscale, lane);
	if (lane == 0u)
		Y[out_idx] = dot;
}
#endif /* CINDER_QUANT_FP4_HIP */
