/*
 * Cinder: engine/kernels/quant_fp8.hip
 *
 * Native zero-copy 2-plane FP8 E4M3FN HIP 7 kernels for AMD R9700 (gfx1201, Wave32):
 *   Reads raw safetensors planes directly without CPU repacking:
 *     - plane 0: W      (const uint8_t *) RowMajor FP8 E4M3FN weights [R, K]
 *     - plane 1: scales (const uint8_t *) native F32 / BF16 / F16 multiplicative scales:
 *                  * scale_layout == 0: InputVec  (per-tensor scalar)
 *                  * scale_layout == 1: OutputVec (per-row [R])
 *                  * scale_layout == 2: Tiled2D   ([ceil((R + tile_row_phase) / tile_r), ceil(K / tile_k)])
 *   Provides 5 scalar / GEMV and 6 matrix-core (WMMA) extern "C" kernels:
 *     - embed_lookup_fp8
 *     - matmul_fp8_gemv
 *     - matmul_fp8_gemm
 *     - moe_gate_up_swiglu_fp8
 *     - moe_down_weighted_reduce_fp8
 *     - matmul_fp8_wmma_fp8 (native FP8 x FP8 WMMA) / matmul_fp8_wmma_f16 (f16-decode fallback)
 *     - moe_grouped_gate_up_swiglu_fp8_wmma_{fp8,f16}, moe_grouped_down_fp8_wmma_{fp8,f16}
 */
#ifndef CINDER_QUANT_FP8_HIP
#define CINDER_QUANT_FP8_HIP

#include "hip_common.hip"

static constexpr uint32_t FP8_SCALE_INPUT_VEC  = 0u;
static constexpr uint32_t FP8_SCALE_OUTPUT_VEC = 1u;
static constexpr uint32_t FP8_SCALE_TILED_2D   = 2u;
static constexpr uint32_t FP8_GEMM_TILE_T      = 4u;

/* -------------------------------------------------------------------------- */
/* Bit-exact IEEE/OCP FP8 E4M3FN -> FP32 decoder & scale reader               */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b)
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

__device__ __forceinline__ float fp8_load_scale(const uint8_t *scales,
						uint32_t       scale_dtype,
						uint32_t       scale_layout,
						uint32_t       row,
						uint32_t       k_blk,
						uint32_t       scale_row_elems,
						uint32_t       tile_r,
						uint32_t       tile_row_phase)
{
	if (scale_layout == FP8_SCALE_INPUT_VEC)
		return read_plane_scalar_f32(scales, scale_dtype, 0ull);
	if (scale_layout == FP8_SCALE_OUTPUT_VEC)
		return read_plane_scalar_f32(scales, scale_dtype, static_cast<uint64_t>(row));
	const uint64_t sr = (static_cast<uint64_t>(row) + static_cast<uint64_t>(tile_row_phase)) /
			    static_cast<uint64_t>(tile_r);
	const uint64_t idx = sr * static_cast<uint64_t>(scale_row_elems) +
			     static_cast<uint64_t>(k_blk);
	return read_plane_scalar_f32(scales, scale_dtype, idx);
}

/* -------------------------------------------------------------------------- */
/* Wave32 FP8 chunk accumulators (vectorized 4-byte interior + scalar tail)   */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ float dot_fp8_chunk_lane(const float   *xp,
						    const uint8_t *wp,
						    uint32_t       len,
						    uint32_t       lane)
{
	float acc = 0.0f;
	if (((reinterpret_cast<uintptr_t>(wp) & 3u) == 0u) && len >= 4u) {
		const uint32_t n4 = len >> 2;
		const uchar4 *wp4 = reinterpret_cast<const uchar4 *>(wp);
		for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
			const uchar4 v = wp4[i4];
			const uint32_t k = i4 << 2;
			acc = fmaf(xp[k + 0u], fp8_e4m3fn_to_f32(v.x), acc);
			acc = fmaf(xp[k + 1u], fp8_e4m3fn_to_f32(v.y), acc);
			acc = fmaf(xp[k + 2u], fp8_e4m3fn_to_f32(v.z), acc);
			acc = fmaf(xp[k + 3u], fp8_e4m3fn_to_f32(v.w), acc);
		}
		for (uint32_t k = (n4 << 2) + lane; k < len; k += 32u)
			acc = fmaf(xp[k], fp8_e4m3fn_to_f32(wp[k]), acc);
	} else {
		for (uint32_t k = lane; k < len; k += 32u)
			acc = fmaf(xp[k], fp8_e4m3fn_to_f32(wp[k]), acc);
	}
	return acc;
}

/* Valid in lane 0 */
__device__ __forceinline__ float dot_fp8_wave32(const float   *x,
						const uint8_t *w_row,
						const uint8_t *scales,
						uint32_t       row,
						uint32_t       K,
						uint32_t       scale_dtype,
						uint32_t       scale_layout,
						uint32_t       tile_r,
						uint32_t       tile_k,
						uint32_t       scale_row_elems,
						uint32_t       tile_row_phase,
						uint32_t       lane)
{
	if (scale_layout != FP8_SCALE_TILED_2D) {
		const float sc = fp8_load_scale(scales, scale_dtype, scale_layout,
						row, 0u, scale_row_elems, tile_r, tile_row_phase);
		const float acc = dot_fp8_chunk_lane(x, w_row, K, lane);
		return wave32_sum(acc) * sc;
	}

	const uint64_t sr = (static_cast<uint64_t>(row) + static_cast<uint64_t>(tile_row_phase)) /
			    static_cast<uint64_t>(tile_r);
	const uint64_t s_row_base = sr * static_cast<uint64_t>(scale_row_elems);
	const uint64_t K64        = static_cast<uint64_t>(K);
	const uint64_t tk64       = static_cast<uint64_t>(tile_k);
	float sum = 0.0f;
	uint64_t kb = 0ull;

	for (uint64_t k0 = 0ull; k0 < K64; k0 += tk64, kb++) {
		const uint32_t blk_len = (K64 - k0 < tk64)
					 ? static_cast<uint32_t>(K64 - k0)
					 : tile_k;
		const float sc = read_plane_scalar_f32(scales, scale_dtype, s_row_base + kb);
		const float blk_acc = dot_fp8_chunk_lane(x + k0, w_row + k0, blk_len, lane);
		sum = fmaf(sc, blk_acc, sum);
	}
	return wave32_sum(sum);
}

__device__ __forceinline__ void accum_fp8_chunk_tile4(const float   *xbase,
						      uint64_t       K64,
						      uint32_t       nt,
						      const uint8_t *wp,
						      uint32_t       len,
						      uint32_t       lane,
						      float          acc[FP8_GEMM_TILE_T])
{
	if (((reinterpret_cast<uintptr_t>(wp) & 3u) == 0u) && len >= 4u) {
		const uint32_t n4 = len >> 2;
		const uchar4 *wp4 = reinterpret_cast<const uchar4 *>(wp);
		for (uint32_t i4 = lane; i4 < n4; i4 += 32u) {
			const uchar4 v = wp4[i4];
			const float w0 = fp8_e4m3fn_to_f32(v.x);
			const float w1 = fp8_e4m3fn_to_f32(v.y);
			const float w2 = fp8_e4m3fn_to_f32(v.z);
			const float w3 = fp8_e4m3fn_to_f32(v.w);
			const uint64_t k = static_cast<uint64_t>(i4) << 2;
#pragma unroll
			for (uint32_t ti = 0u; ti < FP8_GEMM_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64 + k;
					acc[ti] = fmaf(xt[0], w0, acc[ti]);
					acc[ti] = fmaf(xt[1], w1, acc[ti]);
					acc[ti] = fmaf(xt[2], w2, acc[ti]);
					acc[ti] = fmaf(xt[3], w3, acc[ti]);
				}
			}
		}
		for (uint32_t k = (n4 << 2) + lane; k < len; k += 32u) {
			const float wf = fp8_e4m3fn_to_f32(wp[k]);
#pragma unroll
			for (uint32_t ti = 0u; ti < FP8_GEMM_TILE_T; ti++) {
				if (ti < nt)
					acc[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 +
							     static_cast<uint64_t>(k)],
						       wf, acc[ti]);
			}
		}
	} else {
		for (uint32_t k = lane; k < len; k += 32u) {
			const float wf = fp8_e4m3fn_to_f32(wp[k]);
#pragma unroll
			for (uint32_t ti = 0u; ti < FP8_GEMM_TILE_T; ti++) {
				if (ti < nt)
					acc[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 +
							     static_cast<uint64_t>(k)],
						       wf, acc[ti]);
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup_fp8: 2-plane FP8 embedding lookup -> FP32 [T, D]           */
/*    Grid: (n_tokens, 1, 1), Block: (256, 1, 1)                              */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void embed_lookup_fp8(
	const uint8_t *W,
	const uint8_t *scales,
	const int32_t *token_ids,
	float         *out,
	uint32_t       n_tokens,
	uint32_t       d_model,
	uint32_t       scale_dtype,
	uint32_t       scale_layout,
	uint32_t       w_row_bytes,
	uint32_t       tile_r,
	uint32_t       tile_k,
	uint32_t       scale_row_elems,
	uint32_t       tile_row_phase,
	int32_t        single_tok_id)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	if (tgid >= n_tokens)
		return;

	const uint32_t tok = (single_tok_id >= 0)
			     ? static_cast<uint32_t>(single_tok_id)
			     : static_cast<uint32_t>(token_ids[tgid]);
	const uint8_t *w_row = W + static_cast<uint64_t>(tok) * static_cast<uint64_t>(w_row_bytes);
	float         *dst   = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(d_model);

	if (scale_layout != FP8_SCALE_TILED_2D) {
		const float sc = fp8_load_scale(scales, scale_dtype, scale_layout,
						tok, 0u, scale_row_elems, tile_r, tile_row_phase);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = fp8_e4m3fn_to_f32(w_row[i]) * sc;
		return;
	}

	const uint64_t sr = (static_cast<uint64_t>(tok) + static_cast<uint64_t>(tile_row_phase)) /
			    static_cast<uint64_t>(tile_r);
	const uint64_t s_row_base = sr * static_cast<uint64_t>(scale_row_elems);
	for (uint32_t i = tid; i < d_model; i += tg_size) {
		const uint64_t kb = static_cast<uint64_t>(i / tile_k);
		const float sc = read_plane_scalar_f32(scales, scale_dtype, s_row_base + kb);
		dst[i] = fp8_e4m3fn_to_f32(w_row[i]) * sc;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. matmul_fp8_gemv: decode GEMV (4 wave32 rows per workgroup)              */
/*    Grid: (ceil(R / 4), n_tokens, 1), Block: (128, 1, 1)                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_fp8_gemv(
	const float   *X,
	const uint8_t *W,
	const uint8_t *scales,
	const float   *bias,
	float         *Y,
	uint32_t       n_tokens,
	uint32_t       K,
	uint32_t       R,
	uint32_t       scale_dtype,
	uint32_t       scale_layout,
	uint32_t       w_row_bytes,
	uint32_t       tile_r,
	uint32_t       tile_k,
	uint32_t       scale_row_elems,
	uint32_t       tile_row_phase,
	uint32_t       has_bias)
{
	const uint32_t n_sg = blockDim.x >> 5;
	const uint32_t sg   = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t r    = blockIdx.x * n_sg + sg;
	const uint32_t t    = blockIdx.y;
	if (r >= R || t >= n_tokens)
		return;

	const float   *xt    = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint8_t *w_row = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(w_row_bytes);
	const float    dot   = dot_fp8_wave32(xt, w_row, scales, r, K,
					      scale_dtype, scale_layout,
					      tile_r, tile_k, scale_row_elems,
					      tile_row_phase, lane);
	if (lane == 0u) {
		const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
		Y[static_cast<uint64_t>(t) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = dot + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 3. matmul_fp8_gemm: 4-token tiled prefill GEMM (4 wave32 rows / workgroup) */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1), Block: (128, 1, 1)          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_fp8_gemm(
	const float   *X,
	const uint8_t *W,
	const uint8_t *scales,
	const float   *bias,
	float         *Y,
	uint32_t       n_tokens,
	uint32_t       K,
	uint32_t       R,
	uint32_t       scale_dtype,
	uint32_t       scale_layout,
	uint32_t       w_row_bytes,
	uint32_t       tile_r,
	uint32_t       tile_k,
	uint32_t       scale_row_elems,
	uint32_t       tile_row_phase,
	uint32_t       has_bias)
{
	const uint32_t n_sg = blockDim.x >> 5;
	const uint32_t sg   = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t r    = blockIdx.x * n_sg + sg;
	const uint32_t t0   = blockIdx.y * FP8_GEMM_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;

	const uint32_t nt    = (n_tokens - t0 < FP8_GEMM_TILE_T) ? (n_tokens - t0) : FP8_GEMM_TILE_T;
	const uint8_t *w_row = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(w_row_bytes);
	const float    bv    = (has_bias != 0u) ? bias[r] : 0.0f;
	const uint64_t K64   = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;

	float sum[FP8_GEMM_TILE_T] = {0.0f, 0.0f, 0.0f, 0.0f};

	if (scale_layout != FP8_SCALE_TILED_2D) {
		const float sc = fp8_load_scale(scales, scale_dtype, scale_layout,
						r, 0u, scale_row_elems, tile_r, tile_row_phase);
		accum_fp8_chunk_tile4(xbase, K64, nt, w_row, K, lane, sum);
#pragma unroll
		for (uint32_t ti = 0u; ti < FP8_GEMM_TILE_T; ti++) {
			if (ti < nt) {
				const float total = wave32_sum(sum[ti]) * sc;
				if (lane == 0u)
					Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) +
					  static_cast<uint64_t>(r)] = total + bv;
			}
		}
		return;
	}

	const uint64_t sr = (static_cast<uint64_t>(r) + static_cast<uint64_t>(tile_row_phase)) /
			    static_cast<uint64_t>(tile_r);
	const uint64_t s_row_base = sr * static_cast<uint64_t>(scale_row_elems);
	const uint64_t tk64       = static_cast<uint64_t>(tile_k);
	uint64_t kb = 0ull;

	for (uint64_t k0 = 0ull; k0 < K64; k0 += tk64, kb++) {
		const uint32_t blk_len = (K64 - k0 < tk64)
					 ? static_cast<uint32_t>(K64 - k0)
					 : tile_k;
		const float sc = read_plane_scalar_f32(scales, scale_dtype, s_row_base + kb);
		float blk_acc[FP8_GEMM_TILE_T] = {0.0f, 0.0f, 0.0f, 0.0f};
		accum_fp8_chunk_tile4(xbase + k0, K64, nt, w_row + k0, blk_len, lane, blk_acc);
#pragma unroll
		for (uint32_t ti = 0u; ti < FP8_GEMM_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(sc, blk_acc[ti], sum[ti]);
		}
	}

#pragma unroll
	for (uint32_t ti = 0u; ti < FP8_GEMM_TILE_T; ti++) {
		if (ti < nt) {
			const float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) +
				  static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 4. moe_gate_up_swiglu_fp8: separate or fused FP8 MoE Gate+Up SwiGLU        */
/*    Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)     */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_gate_up_swiglu_fp8(
	const float   *X,
	const uint8_t *g_w,
	const uint8_t *g_s,
	const uint8_t *u_w,
	const uint8_t *u_s,
	const int32_t *expert_ids,
	float         *moe_act,
	uint32_t       n_tokens,
	uint32_t       d_model,
	uint32_t       d_ff_exp,
	uint32_t       top_k,
	uint32_t       exp_start,
	uint32_t       exp_end,
	uint32_t       fused_gate_up,
	uint32_t       g_scale_dtype,
	uint32_t       g_scale_layout,
	uint32_t       g_w_row_bytes,
	uint32_t       g_tile_r,
	uint32_t       g_tile_k,
	uint32_t       g_scale_row_elems,
	uint32_t       u_scale_dtype,
	uint32_t       u_scale_layout,
	uint32_t       u_w_row_bytes,
	uint32_t       u_tile_r,
	uint32_t       u_tile_k,
	uint32_t       u_scale_row_elems,
	uint64_t       g_w_exp_stride,
	uint64_t       g_s_exp_stride,
	uint64_t       u_w_exp_stride,
	uint64_t       u_s_exp_stride)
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

	const uint8_t *gw_row = g_w + le * g_w_exp_stride + static_cast<uint64_t>(r)  * static_cast<uint64_t>(g_w_row_bytes);
	const uint8_t *gs_exp = g_s + le * g_s_exp_stride;
	const uint8_t *uw_row = u_w + le * u_w_exp_stride + static_cast<uint64_t>(ur) * static_cast<uint64_t>(u_w_row_bytes);
	const uint8_t *us_exp = u_s + le * u_s_exp_stride;

	const float g = dot_fp8_wave32(xt, gw_row, gs_exp, r, d_model,
				       g_scale_dtype, g_scale_layout,
				       g_tile_r, g_tile_k, g_scale_row_elems, 0u, lane);
	const float u = dot_fp8_wave32(xt, uw_row, us_exp, ur, d_model,
				       u_scale_dtype, u_scale_layout,
				       u_tile_r, u_tile_k, u_scale_row_elems, 0u, lane);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) +
			static_cast<uint64_t>(r)] = silu_f32(g) * u;
}

/* -------------------------------------------------------------------------- */
/* 5. moe_down_weighted_reduce_fp8: FP8 MoE Down + Weighted Reduce            */
/*    Grid: (ceil(d_model / 4), n_tokens, 1), Block: (128, 1, 1)              */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_down_weighted_reduce_fp8(
	const float   *moe_act,
	const uint8_t *d_w,
	const uint8_t *d_s,
	const int32_t *expert_ids,
	const float   *expert_weights,
	float         *out,
	uint32_t       n_tokens,
	uint32_t       d_model,
	uint32_t       d_ff_exp,
	uint32_t       top_k,
	uint32_t       exp_start,
	uint32_t       exp_end,
	uint32_t       scale_dtype,
	uint32_t       scale_layout,
	uint32_t       w_row_bytes,
	uint32_t       tile_r,
	uint32_t       tile_k,
	uint32_t       scale_row_elems,
	uint64_t       w_exp_stride,
	uint64_t       s_exp_stride)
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
		const uint64_t tk = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k) +
				    static_cast<uint64_t>(s);
		const int32_t eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue;
		const uint64_t le     = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
		const float   *act    = moe_act + tk * static_cast<uint64_t>(d_ff_exp);
		const uint8_t *dw_row = d_w + le * w_exp_stride + r64 * static_cast<uint64_t>(w_row_bytes);
		const uint8_t *ds_exp = d_s + le * s_exp_stride;
		const float dv = dot_fp8_wave32(act, dw_row, ds_exp, r, d_ff_exp,
						scale_dtype, scale_layout,
						tile_r, tile_k, scale_row_elems, 0u, lane);
		acc = fmaf(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + r64] = acc;
}

/* -------------------------------------------------------------------------- */
/* 6. Matrix-core (WMMA) dense GEMM + token-grouped MoE kernels               */
/*                                                                            */
/*  *_wmma_fp8: native 2x-rate v_wmma_f32_16x16x16_fp8_fp8. Weights stay raw  */
/*    E4M3FN bytes in LDS; activations are quantized in LDS to E4M3FN with a  */
/*    per-row dynamic scale s_x = amax / 448 over each scale block of K       */
/*    (block_k = tile_k for Tiled2D, 128 otherwise). Each block accumulates   */
/*    into a block-local FP32 tile that is folded into the running result as  */
/*    c_total += c_blk * (s_x[m] * s_w[n]) once per block.                    */
/*  *_wmma_f16: weights decode to fp8 * scale in f16 LDS tiles and run        */
/*    v_wmma_f32_16x16x16_f16, valid for every legal tile_r / tile_k /        */
/*    tile_row_phase.                                                         */
/* -------------------------------------------------------------------------- */

/*
 * f16 fallback weight tile: sh_B[64][WMMA_LDS] = fp8 * scale for B[n0 .. n0 + 64) x [k0, k0 + 32).
 * Thread (row = tid >> 1, kh = tid & 1) decodes elements [k0 + 16 * kh, +16) of weight row
 * row_off + n0 + row (row_off = d_ff_exp selects the up half of a fused gate+up tensor). Tiled2D
 * scales are resolved per (row, k / tile_k), so any tile_r / tile_k / tile_row_phase is exact.
 */
__device__ __forceinline__ void fp8_wmma_load_b_tile_f16(gpu_f16       *sh_B,
							 const uint8_t *W,
							 const uint8_t *scales,
							 uint32_t       scale_dtype,
							 uint32_t       scale_layout,
							 uint32_t       w_row_bytes,
							 uint32_t       tile_r,
							 uint32_t       tile_k,
							 uint32_t       scale_row_elems,
							 uint32_t       tile_row_phase,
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
	const uint32_t wrow  = n + row_off;
	const uint8_t *wr    = W + static_cast<uint64_t>(wrow) * static_cast<uint64_t>(w_row_bytes);
	const bool     tiled = (scale_layout == FP8_SCALE_TILED_2D);
	uint32_t       blk   = tiled ? (kb / tile_k) : 0u;
	uint64_t       next  = static_cast<uint64_t>(blk + 1u) * static_cast<uint64_t>(tile_k);
	float          sc    = fp8_load_scale(scales, scale_dtype, scale_layout, wrow, blk,
					      scale_row_elems, tile_r, tile_row_phase);
	float          v[16];
#pragma unroll
	for (uint32_t e = 0u; e < 16u; e++) {
		const uint32_t k = kb + e;
		if (k >= K) {
			v[e] = 0.0f;
			continue;
		}
		if (tiled) {
			bool moved = false;
			while (static_cast<uint64_t>(k) >= next) {
				blk++;
				next += static_cast<uint64_t>(tile_k);
				moved = true;
			}
			if (moved)
				sc = fp8_load_scale(scales, scale_dtype, scale_layout, wrow, blk,
						    scale_row_elems, tile_r, tile_row_phase);
		}
		v[e] = fp8_e4m3fn_to_f32(wr[k]) * sc;
	}
	wmma_store_f32x16<gpu_f16>(dst, v);
}

#if CINDER_HAS_NATIVE_FP8_WMMA
/*
 * Native FP8 weight tile: raw E4M3FN bytes of B[n0 .. n0 + 64) x [k0, k0 + 32) as
 * sh_B8[64][WMMA_LDS]; bytes with k >= k_end (end of the scale block or of K) are zero (+0).
 */
__device__ __forceinline__ void fp8_wmma_load_b_tile_fp8(uint8_t       *sh_B8,
							 const uint8_t *W,
							 uint32_t       w_row_bytes,
							 uint32_t       row_off,
							 uint32_t       n0,
							 uint32_t       n_valid,
							 uint32_t       k0,
							 uint32_t       k_end,
							 uint32_t       tid)
{
	const uint32_t row   = tid >> 1;
	const uint32_t kh    = tid & 1u;
	const uint32_t n     = n0 + row;
	const uint32_t kb    = k0 + kh * 16u;
	uint32_t       pk[4] = {0u, 0u, 0u, 0u};
	if (n < n_valid && kb < k_end) {
		const uint8_t *src   = W + static_cast<uint64_t>(n + row_off) * static_cast<uint64_t>(w_row_bytes) + kb;
		const uint32_t avail = k_end - kb;
		if (avail >= 16u && (reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
			const uint32_t *s32 = reinterpret_cast<const uint32_t *>(src);
#pragma unroll
			for (uint32_t j = 0u; j < 4u; j++)
				pk[j] = s32[j];
		} else {
#pragma unroll
			for (uint32_t e = 0u; e < 16u; e++) {
				if (e < avail)
					pk[e >> 2] |= static_cast<uint32_t>(src[e]) << ((e & 3u) * 8u);
			}
		}
	}
	gpu_memcpy(sh_B8 + row * WMMA_LDS + kh * 16u, pk, sizeof(pk));
}

__device__ __forceinline__ uint32_t fp8_wmma_gcd(uint32_t a, uint32_t b)
{
	while (b != 0u) {
		const uint32_t t = a % b;
		a                = b;
		b                = t;
	}
	return a;
}

/*
 * Activation scale-block length along K: the weight scale tile (gcd of both operands' tiles for
 * gate + up) when an operand is Tiled2D, otherwise 128. Every block then lies inside exactly one
 * weight scale tile per operand.
 */
__device__ __forceinline__ uint32_t fp8_wmma_block_k(uint32_t layout_a,
						     uint32_t tile_k_a,
						     uint32_t layout_b,
						     uint32_t tile_k_b)
{
	uint32_t bk = 0u;
	if (layout_a == FP8_SCALE_TILED_2D && tile_k_a > 0u)
		bk = tile_k_a;
	if (layout_b == FP8_SCALE_TILED_2D && tile_k_b > 0u)
		bk = (bk == 0u) ? tile_k_b : fp8_wmma_gcd(bk, tile_k_b);
	return (bk != 0u) ? bk : 128u;
}

/*
 * Per-row dynamic activation scale of one scale block X[0 .. 64) x [kb0, kb1):
 * sh_sx[m] = amax / 448, sh_inv[m] = 448 / amax (0 for an all-zero / vanishing row).
 * Contains two barriers; all 128 threads must call it.
 */
__device__ __forceinline__ void fp8_wmma_block_scales(float       *sh_part,
						      float       *sh_sx,
						      float       *sh_inv,
						      const float *X,
						      uint32_t     rows_valid,
						      uint32_t     kb0,
						      uint32_t     kb1,
						      uint32_t     K,
						      uint32_t     tid)
{
	hip_wmma_row_amax_partial(sh_part, X, rows_valid, kb0, kb1, K, tid);
	__syncthreads();
	if (tid < WMMA_BM) {
		const float a = fmaxf(sh_part[2u * tid], sh_part[2u * tid + 1u]);
		sh_sx[tid]    = a / 448.0f;
		sh_inv[tid]   = (a >= 1.0e-30f) ? (448.0f / a) : 0.0f;
	}
	__syncthreads();
}

/* Weight scale of the lane's output column of each fragment column j (0 when out of range). */
__device__ __forceinline__ void fp8_wmma_col_scales(float         (&sw)[2],
						    const uint8_t *scales,
						    uint32_t       scale_dtype,
						    uint32_t       scale_layout,
						    uint32_t       blk,
						    uint32_t       scale_row_elems,
						    uint32_t       tile_r,
						    uint32_t       tile_row_phase,
						    uint32_t       row_off,
						    uint32_t       n0,
						    uint32_t       n_valid,
						    uint32_t       wave,
						    uint32_t       lane)
{
	const uint32_t wn = wave & 1u;
#pragma unroll
	for (uint32_t fj = 0u; fj < 2u; fj++) {
		const uint32_t n = n0 + wn * 32u + fj * 16u + wmma_c_col(lane, 0u);
		sw[fj]           = (n < n_valid)
				   ? fp8_load_scale(scales, scale_dtype, scale_layout, n + row_off, blk,
						    scale_row_elems, tile_r, tile_row_phase)
				   : 0.0f;
	}
}

/* c_total += c_blk * (s_x[row] * s_w[col]); c_blk is cleared for the next scale block. */
__device__ __forceinline__ void fp8_wmma_fold_block(f32x8 (&c_total)[2][2],
						    f32x8 (&c_blk)[2][2],
						    const float *sh_sx,
						    const float (&sw)[2],
						    uint32_t wave,
						    uint32_t lane)
{
	const uint32_t wm = wave >> 1;
#pragma unroll
	for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
		for (uint32_t fj = 0u; fj < 2u; fj++) {
#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const float sx = sh_sx[wm * 32u + fi * 16u + wmma_c_row(lane, e)];
				c_total[fi][fj][e] = fmaf(c_blk[fi][fj][e], sx * sw[fj], c_total[fi][fj][e]);
			}
			c_blk[fi][fj] = wmma_zero_acc();
		}
	}
}

/* Shared activation staging buffer: 4 sub-tiles for the single-pass block_k == 128 fast path,
 * or 1 sub-tile + reduction/inv scratch for general block_k != 128. */
union Fp8WmmaActLds {
	uint8_t a4[4][WMMA_BM * WMMA_LDS];
	struct {
		uint8_t a1[WMMA_BM * WMMA_LDS];
		float   part[WMMA_THREADS];
		float   inv[WMMA_BM];
	} gen;
};

__device__ __forceinline__ void matmul_fp8_wmma_fp8_impl(const float   *X,
							 const uint8_t *W,
							 const uint8_t *scales,
							 const float   *bias,
							 float         *Y,
							 uint32_t       n_tokens,
							 uint32_t       K,
							 uint32_t       R,
							 uint32_t       scale_dtype,
							 uint32_t       scale_layout,
							 uint32_t       w_row_bytes,
							 uint32_t       tile_r,
							 uint32_t       tile_k,
							 uint32_t       scale_row_elems,
							 uint32_t       tile_row_phase,
							 uint32_t       has_bias)
{
	__shared__ Fp8WmmaActLds sh_act __attribute__((aligned(16)));
	__shared__ uint8_t       sh_B8[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ float         sh_sx[WMMA_BM];

	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;
	const uint32_t tid        = threadIdx.x;
	const uint32_t wave       = tid >> 5;
	const uint32_t lane       = tid & 31u;
	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;
	const float   *Xt         = X + static_cast<uint64_t>(m0) * K;
	const bool     tiled      = (scale_layout == FP8_SCALE_TILED_2D);
	const uint32_t block_k    = fp8_wmma_block_k(scale_layout, tile_k, 0u, 0u);

	f32x8 c_total[2][2];
	f32x8 c_blk[2][2];
#pragma unroll
	for (uint32_t i = 0u; i < 2u; i++) {
#pragma unroll
		for (uint32_t j = 0u; j < 2u; j++) {
			c_total[i][j] = wmma_zero_acc();
			c_blk[i][j]   = wmma_zero_acc();
		}
	}
	float sw[2];
	if (!tiled)
		fp8_wmma_col_scales(sw, scales, scale_dtype, scale_layout, 0u, scale_row_elems, tile_r,
				    tile_row_phase, 0u, n0, R, wave, lane);

	if (block_k == 128u) {
		for (uint32_t kb0 = 0u; kb0 < K; kb0 += 128u) {
			const uint32_t kb1 = (K - kb0 < 128u) ? K : (kb0 + 128u);
			hip_wmma_stage_a_block128_fp8(sh_act.a4, sh_sx, Xt, rows_valid, kb0, kb1, K, wave, lane);
			if (tiled)
				fp8_wmma_col_scales(sw, scales, scale_dtype, scale_layout, kb0 / tile_k,
						    scale_row_elems, tile_r, tile_row_phase, 0u, n0, R, wave, lane);
			const uint32_t n_steps = (kb1 - kb0 + WMMA_BK - 1u) / WMMA_BK;
			for (uint32_t s = 0u; s < n_steps; s++) {
				const uint32_t k0 = kb0 + s * WMMA_BK;
				fp8_wmma_load_b_tile_fp8(sh_B8, W, w_row_bytes, 0u, n0, R, k0, kb1, tid);
				__syncthreads();
				hip_wmma_kstep_fp8(sh_act.a4[s], sh_B8, c_blk, wave, lane);
				if (s + 1u < n_steps)
					__syncthreads();
			}
			fp8_wmma_fold_block(c_total, c_blk, sh_sx, sw, wave, lane);
			if (kb1 < K)
				__syncthreads();
		}
	} else {
		for (uint32_t kb0 = 0u; kb0 < K; kb0 += block_k) {
			const uint32_t kb1 = (K - kb0 < block_k) ? K : (kb0 + block_k);
			fp8_wmma_block_scales(sh_act.gen.part, sh_sx, sh_act.gen.inv, Xt, rows_valid, kb0, kb1, K, tid);
			if (tiled)
				fp8_wmma_col_scales(sw, scales, scale_dtype, scale_layout, kb0 / tile_k,
						    scale_row_elems, tile_r, tile_row_phase, 0u, n0, R, wave, lane);
			for (uint32_t k0 = kb0; k0 < kb1; k0 += WMMA_BK) {
				hip_wmma_pack_a_tile_fp8(sh_act.gen.a1, Xt, sh_act.gen.inv, rows_valid, k0, kb1, K, tid);
				fp8_wmma_load_b_tile_fp8(sh_B8, W, w_row_bytes, 0u, n0, R, k0, kb1, tid);
				__syncthreads();
				hip_wmma_kstep_fp8(sh_act.gen.a1, sh_B8, c_blk, wave, lane);
				__syncthreads();
			}
			fp8_wmma_fold_block(c_total, c_blk, sh_sx, sw, wave, lane);
			if (kb1 < K)
				__syncthreads();
		}
	}
	hip_wmma_epilogue_store(Y + static_cast<uint64_t>(m0) * R, R, bias, has_bias, c_total, rows_valid,
				n0, R, wave, lane);
}
#endif /* CINDER_HAS_NATIVE_FP8_WMMA */

__device__ __forceinline__ void matmul_fp8_wmma_f16_impl(const float   *X,
							 const uint8_t *W,
							 const uint8_t *scales,
							 const float   *bias,
							 float         *Y,
							 uint32_t       n_tokens,
							 uint32_t       K,
							 uint32_t       R,
							 uint32_t       scale_dtype,
							 uint32_t       scale_layout,
							 uint32_t       w_row_bytes,
							 uint32_t       tile_r,
							 uint32_t       tile_k,
							 uint32_t       scale_row_elems,
							 uint32_t       tile_row_phase,
							 uint32_t       has_bias)
{
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;
	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;
	hip_wmma_gemm_block<gpu_f16>(X + static_cast<uint64_t>(m0) * K, rows_valid, K,
				     Y + static_cast<uint64_t>(m0) * R, R, bias, has_bias, n0, R,
				     [&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
					      fp8_wmma_load_b_tile_f16(sh_B, W, scales, scale_dtype,
								       scale_layout, w_row_bytes, tile_r,
								       tile_k, scale_row_elems,
								       tile_row_phase, 0u, n0, R, k0, K, tid);
				      });
}

#if CINDER_HAS_NATIVE_FP8_WMMA
__device__ __forceinline__ void moe_grouped_gate_up_fp8_wmma_fp8_impl(const float      *sorted_x,
								      const uint8_t    *g_w,
								      const uint8_t    *g_s,
								      const uint8_t    *u_w,
								      const uint8_t    *u_s,
								      const HipMoeTile *tile_map,
								      const uint32_t   *tile_count,
								      float            *sorted_act,
								      uint32_t          d_model,
								      uint32_t          d_ff_exp,
								      uint32_t          fused_gate_up,
								      uint32_t          g_scale_dtype,
								      uint32_t          g_scale_layout,
								      uint32_t          g_w_row_bytes,
								      uint32_t          g_tile_r,
								      uint32_t          g_tile_k,
								      uint32_t          g_scale_row_elems,
								      uint32_t          u_scale_dtype,
								      uint32_t          u_scale_layout,
								      uint32_t          u_w_row_bytes,
								      uint32_t          u_tile_r,
								      uint32_t          u_tile_k,
								      uint32_t          u_scale_row_elems,
								      uint64_t          g_w_exp_stride,
								      uint64_t          g_s_exp_stride,
								      uint64_t          u_w_exp_stride,
								      uint64_t          u_s_exp_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	__shared__ Fp8WmmaActLds sh_act __attribute__((aligned(16)));
	__shared__ uint8_t       sh_Bg8[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ uint8_t       sh_Bu8[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ float         sh_sx[WMMA_BM];

	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_ff_exp)
		return;
	const uint32_t tid        = threadIdx.x;
	const uint32_t wave       = tid >> 5;
	const uint32_t lane       = tid & 31u;
	const uint32_t rows_valid = tile.m_len;
	const float   *Xt         = sorted_x + static_cast<uint64_t>(tile.m_start) * d_model;
	const uint64_t le         = static_cast<uint64_t>(tile.local_exp);
	const uint8_t *gw         = g_w + le * g_w_exp_stride;
	const uint8_t *gs         = g_s + le * g_s_exp_stride;
	const uint8_t *uw         = u_w + le * u_w_exp_stride;
	const uint8_t *us         = u_s + le * u_s_exp_stride;
	const uint32_t u_row_off  = (fused_gate_up != 0u) ? d_ff_exp : 0u;
	const bool     g_tiled    = (g_scale_layout == FP8_SCALE_TILED_2D);
	const bool     u_tiled    = (u_scale_layout == FP8_SCALE_TILED_2D);
	const uint32_t block_k    = fp8_wmma_block_k(g_scale_layout, g_tile_k, u_scale_layout, u_tile_k);

	f32x8 cg_total[2][2];
	f32x8 cu_total[2][2];
	f32x8 cg_blk[2][2];
	f32x8 cu_blk[2][2];
#pragma unroll
	for (uint32_t i = 0u; i < 2u; i++) {
#pragma unroll
		for (uint32_t j = 0u; j < 2u; j++) {
			cg_total[i][j] = wmma_zero_acc();
			cu_total[i][j] = wmma_zero_acc();
			cg_blk[i][j]   = wmma_zero_acc();
			cu_blk[i][j]   = wmma_zero_acc();
		}
	}
	float swg[2];
	float swu[2];
	if (!g_tiled)
		fp8_wmma_col_scales(swg, gs, g_scale_dtype, g_scale_layout, 0u, g_scale_row_elems, g_tile_r,
				    0u, 0u, n0, d_ff_exp, wave, lane);
	if (!u_tiled)
		fp8_wmma_col_scales(swu, us, u_scale_dtype, u_scale_layout, 0u, u_scale_row_elems, u_tile_r,
				    0u, u_row_off, n0, d_ff_exp, wave, lane);

	if (block_k == 128u) {
		for (uint32_t kb0 = 0u; kb0 < d_model; kb0 += 128u) {
			const uint32_t kb1 = (d_model - kb0 < 128u) ? d_model : (kb0 + 128u);
			hip_wmma_stage_a_block128_fp8(sh_act.a4, sh_sx, Xt, rows_valid, kb0, kb1, d_model, wave, lane);
			if (g_tiled)
				fp8_wmma_col_scales(swg, gs, g_scale_dtype, g_scale_layout, kb0 / g_tile_k,
						    g_scale_row_elems, g_tile_r, 0u, 0u, n0, d_ff_exp, wave, lane);
			if (u_tiled)
				fp8_wmma_col_scales(swu, us, u_scale_dtype, u_scale_layout, kb0 / u_tile_k,
						    u_scale_row_elems, u_tile_r, 0u, u_row_off, n0, d_ff_exp, wave,
						    lane);
			const uint32_t n_steps = (kb1 - kb0 + WMMA_BK - 1u) / WMMA_BK;
			for (uint32_t s = 0u; s < n_steps; s++) {
				const uint32_t k0 = kb0 + s * WMMA_BK;
				fp8_wmma_load_b_tile_fp8(sh_Bg8, gw, g_w_row_bytes, 0u, n0, d_ff_exp, k0, kb1, tid);
				fp8_wmma_load_b_tile_fp8(sh_Bu8, uw, u_w_row_bytes, u_row_off, n0, d_ff_exp, k0, kb1,
							 tid);
				__syncthreads();
				hip_wmma_kstep2_fp8(sh_act.a4[s], sh_Bg8, sh_Bu8, cg_blk, cu_blk, wave, lane);
				if (s + 1u < n_steps)
					__syncthreads();
			}
			fp8_wmma_fold_block(cg_total, cg_blk, sh_sx, swg, wave, lane);
			fp8_wmma_fold_block(cu_total, cu_blk, sh_sx, swu, wave, lane);
			if (kb1 < d_model)
				__syncthreads();
		}
	} else {
		for (uint32_t kb0 = 0u; kb0 < d_model; kb0 += block_k) {
			const uint32_t kb1 = (d_model - kb0 < block_k) ? d_model : (kb0 + block_k);
			fp8_wmma_block_scales(sh_act.gen.part, sh_sx, sh_act.gen.inv, Xt, rows_valid, kb0, kb1,
					      d_model, tid);
			if (g_tiled)
				fp8_wmma_col_scales(swg, gs, g_scale_dtype, g_scale_layout, kb0 / g_tile_k,
						    g_scale_row_elems, g_tile_r, 0u, 0u, n0, d_ff_exp, wave, lane);
			if (u_tiled)
				fp8_wmma_col_scales(swu, us, u_scale_dtype, u_scale_layout, kb0 / u_tile_k,
						    u_scale_row_elems, u_tile_r, 0u, u_row_off, n0, d_ff_exp, wave,
						    lane);
			for (uint32_t k0 = kb0; k0 < kb1; k0 += WMMA_BK) {
				hip_wmma_pack_a_tile_fp8(sh_act.gen.a1, Xt, sh_act.gen.inv, rows_valid, k0, kb1,
							 d_model, tid);
				fp8_wmma_load_b_tile_fp8(sh_Bg8, gw, g_w_row_bytes, 0u, n0, d_ff_exp, k0, kb1, tid);
				fp8_wmma_load_b_tile_fp8(sh_Bu8, uw, u_w_row_bytes, u_row_off, n0, d_ff_exp, k0, kb1,
							 tid);
				__syncthreads();
				hip_wmma_kstep2_fp8(sh_act.gen.a1, sh_Bg8, sh_Bu8, cg_blk, cu_blk, wave, lane);
				__syncthreads();
			}
			fp8_wmma_fold_block(cg_total, cg_blk, sh_sx, swg, wave, lane);
			fp8_wmma_fold_block(cu_total, cu_blk, sh_sx, swu, wave, lane);
			if (kb1 < d_model)
				__syncthreads();
		}
	}
	hip_wmma_epilogue_swiglu_store(sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp, d_ff_exp,
				       cg_total, cu_total, rows_valid, n0, d_ff_exp, wave, lane);
}
#endif /* CINDER_HAS_NATIVE_FP8_WMMA */

__device__ __forceinline__ void moe_grouped_gate_up_fp8_wmma_f16_impl(const float      *sorted_x,
								      const uint8_t    *g_w,
								      const uint8_t    *g_s,
								      const uint8_t    *u_w,
								      const uint8_t    *u_s,
								      const HipMoeTile *tile_map,
								      const uint32_t   *tile_count,
								      float            *sorted_act,
								      uint32_t          d_model,
								      uint32_t          d_ff_exp,
								      uint32_t          fused_gate_up,
								      uint32_t          g_scale_dtype,
								      uint32_t          g_scale_layout,
								      uint32_t          g_w_row_bytes,
								      uint32_t          g_tile_r,
								      uint32_t          g_tile_k,
								      uint32_t          g_scale_row_elems,
								      uint32_t          u_scale_dtype,
								      uint32_t          u_scale_layout,
								      uint32_t          u_w_row_bytes,
								      uint32_t          u_tile_r,
								      uint32_t          u_tile_k,
								      uint32_t          u_scale_row_elems,
								      uint64_t          g_w_exp_stride,
								      uint64_t          g_s_exp_stride,
								      uint64_t          u_w_exp_stride,
								      uint64_t          u_s_exp_stride)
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
	hip_wmma_gemm2_swiglu_block<gpu_f16>(
		sorted_x + static_cast<uint64_t>(tile.m_start) * d_model, tile.m_len, d_model,
		sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp, d_ff_exp, n0, d_ff_exp,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			fp8_wmma_load_b_tile_f16(sh_B, gw, gs, g_scale_dtype, g_scale_layout, g_w_row_bytes,
						 g_tile_r, g_tile_k, g_scale_row_elems, 0u, 0u, n0,
						 d_ff_exp, k0, d_model, tid);
		},
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			fp8_wmma_load_b_tile_f16(sh_B, uw, us, u_scale_dtype, u_scale_layout, u_w_row_bytes,
						 u_tile_r, u_tile_k, u_scale_row_elems, 0u, u_row_off, n0,
						 d_ff_exp, k0, d_model, tid);
		});
}

#if CINDER_HAS_NATIVE_FP8_WMMA
__device__ __forceinline__ void moe_grouped_down_fp8_wmma_fp8_impl(const float      *sorted_act,
								   const uint8_t    *d_w,
								   const uint8_t    *d_s,
								   const HipMoeTile *tile_map,
								   const uint32_t   *tile_count,
								   float            *sorted_out,
								   uint32_t          d_ff_exp,
								   uint32_t          d_model,
								   uint32_t          scale_dtype,
								   uint32_t          scale_layout,
								   uint32_t          w_row_bytes,
								   uint32_t          tile_r,
								   uint32_t          tile_k,
								   uint32_t          scale_row_elems,
								   uint64_t          w_exp_stride,
								   uint64_t          s_exp_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	__shared__ Fp8WmmaActLds sh_act __attribute__((aligned(16)));
	__shared__ uint8_t       sh_B8[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ float         sh_sx[WMMA_BM];

	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_model)
		return;
	const uint32_t tid        = threadIdx.x;
	const uint32_t wave       = tid >> 5;
	const uint32_t lane       = tid & 31u;
	const uint32_t rows_valid = tile.m_len;
	const float   *Xt         = sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp;
	const uint64_t le         = static_cast<uint64_t>(tile.local_exp);
	const uint8_t *dw         = d_w + le * w_exp_stride;
	const uint8_t *ds         = d_s + le * s_exp_stride;
	const bool     tiled      = (scale_layout == FP8_SCALE_TILED_2D);
	const uint32_t block_k    = fp8_wmma_block_k(scale_layout, tile_k, 0u, 0u);

	f32x8 c_total[2][2];
	f32x8 c_blk[2][2];
#pragma unroll
	for (uint32_t i = 0u; i < 2u; i++) {
#pragma unroll
		for (uint32_t j = 0u; j < 2u; j++) {
			c_total[i][j] = wmma_zero_acc();
			c_blk[i][j]   = wmma_zero_acc();
		}
	}
	float sw[2];
	if (!tiled)
		fp8_wmma_col_scales(sw, ds, scale_dtype, scale_layout, 0u, scale_row_elems, tile_r, 0u, 0u,
				    n0, d_model, wave, lane);

	if (block_k == 128u) {
		for (uint32_t kb0 = 0u; kb0 < d_ff_exp; kb0 += 128u) {
			const uint32_t kb1 = (d_ff_exp - kb0 < 128u) ? d_ff_exp : (kb0 + 128u);
			hip_wmma_stage_a_block128_fp8(sh_act.a4, sh_sx, Xt, rows_valid, kb0, kb1, d_ff_exp, wave, lane);
			if (tiled)
				fp8_wmma_col_scales(sw, ds, scale_dtype, scale_layout, kb0 / tile_k,
						    scale_row_elems, tile_r, 0u, 0u, n0, d_model, wave, lane);
			const uint32_t n_steps = (kb1 - kb0 + WMMA_BK - 1u) / WMMA_BK;
			for (uint32_t s = 0u; s < n_steps; s++) {
				const uint32_t k0 = kb0 + s * WMMA_BK;
				fp8_wmma_load_b_tile_fp8(sh_B8, dw, w_row_bytes, 0u, n0, d_model, k0, kb1, tid);
				__syncthreads();
				hip_wmma_kstep_fp8(sh_act.a4[s], sh_B8, c_blk, wave, lane);
				if (s + 1u < n_steps)
					__syncthreads();
			}
			fp8_wmma_fold_block(c_total, c_blk, sh_sx, sw, wave, lane);
			if (kb1 < d_ff_exp)
				__syncthreads();
		}
	} else {
		for (uint32_t kb0 = 0u; kb0 < d_ff_exp; kb0 += block_k) {
			const uint32_t kb1 = (d_ff_exp - kb0 < block_k) ? d_ff_exp : (kb0 + block_k);
			fp8_wmma_block_scales(sh_act.gen.part, sh_sx, sh_act.gen.inv, Xt, rows_valid, kb0, kb1,
					      d_ff_exp, tid);
			if (tiled)
				fp8_wmma_col_scales(sw, ds, scale_dtype, scale_layout, kb0 / tile_k,
						    scale_row_elems, tile_r, 0u, 0u, n0, d_model, wave, lane);
			for (uint32_t k0 = kb0; k0 < kb1; k0 += WMMA_BK) {
				hip_wmma_pack_a_tile_fp8(sh_act.gen.a1, Xt, sh_act.gen.inv, rows_valid, k0, kb1,
							 d_ff_exp, tid);
				fp8_wmma_load_b_tile_fp8(sh_B8, dw, w_row_bytes, 0u, n0, d_model, k0, kb1, tid);
				__syncthreads();
				hip_wmma_kstep_fp8(sh_act.gen.a1, sh_B8, c_blk, wave, lane);
				__syncthreads();
			}
			fp8_wmma_fold_block(c_total, c_blk, sh_sx, sw, wave, lane);
			if (kb1 < d_ff_exp)
				__syncthreads();
		}
	}
	hip_wmma_epilogue_store(sorted_out + static_cast<uint64_t>(tile.m_start) * d_model, d_model, nullptr,
				0u, c_total, rows_valid, n0, d_model, wave, lane);
}
#endif /* CINDER_HAS_NATIVE_FP8_WMMA */

__device__ __forceinline__ void moe_grouped_down_fp8_wmma_f16_impl(const float      *sorted_act,
								   const uint8_t    *d_w,
								   const uint8_t    *d_s,
								   const HipMoeTile *tile_map,
								   const uint32_t   *tile_count,
								   float            *sorted_out,
								   uint32_t          d_ff_exp,
								   uint32_t          d_model,
								   uint32_t          scale_dtype,
								   uint32_t          scale_layout,
								   uint32_t          w_row_bytes,
								   uint32_t          tile_r,
								   uint32_t          tile_k,
								   uint32_t          scale_row_elems,
								   uint64_t          w_exp_stride,
								   uint64_t          s_exp_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_model)
		return;
	const uint64_t le = static_cast<uint64_t>(tile.local_exp);
	const uint8_t *dw = d_w + le * w_exp_stride;
	const uint8_t *ds = d_s + le * s_exp_stride;
	hip_wmma_gemm_block<gpu_f16>(
		sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp, tile.m_len, d_ff_exp,
		sorted_out + static_cast<uint64_t>(tile.m_start) * d_model, d_model, nullptr, 0u, n0,
		d_model,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			fp8_wmma_load_b_tile_f16(sh_B, dw, ds, scale_dtype, scale_layout, w_row_bytes, tile_r,
						 tile_k, scale_row_elems, 0u, 0u, n0, d_model, k0, d_ff_exp,
						 tid);
		});
}

#define DEFINE_FP8_WMMA_MATMUL_HIP(NAME, IMPL)                                              \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,                    \
						       const uint8_t *W,                    \
						       const uint8_t *scales,               \
						       const float   *bias,                 \
						       float         *Y,                    \
						       uint32_t       n_tokens,             \
						       uint32_t       K,                    \
						       uint32_t       R,                    \
						       uint32_t       scale_dtype,          \
						       uint32_t       scale_layout,         \
						       uint32_t       w_row_bytes,          \
						       uint32_t       tile_r,               \
						       uint32_t       tile_k,               \
						       uint32_t       scale_row_elems,      \
						       uint32_t       tile_row_phase,       \
						       uint32_t       has_bias)             \
{                                                                                           \
	IMPL(X, W, scales, bias, Y, n_tokens, K, R, scale_dtype, scale_layout, w_row_bytes, \
	     tile_r, tile_k, scale_row_elems, tile_row_phase, has_bias);                    \
}

#define DEFINE_FP8_WMMA_GATE_UP_HIP(NAME, IMPL)                                             \
extern "C" __global__ __launch_bounds__(128) void NAME(const float      *sorted_x,          \
						       const uint8_t    *g_w,               \
						       const uint8_t    *g_s,               \
						       const uint8_t    *u_w,               \
						       const uint8_t    *u_s,               \
						       const HipMoeTile *tile_map,          \
						       const uint32_t   *tile_count,        \
						       float            *sorted_act,        \
						       uint32_t          d_model,           \
						       uint32_t          d_ff_exp,          \
						       uint32_t          fused_gate_up,     \
						       uint32_t          g_scale_dtype,     \
						       uint32_t          g_scale_layout,    \
						       uint32_t          g_w_row_bytes,     \
						       uint32_t          g_tile_r,          \
						       uint32_t          g_tile_k,          \
						       uint32_t          g_scale_row_elems, \
						       uint32_t          u_scale_dtype,     \
						       uint32_t          u_scale_layout,    \
						       uint32_t          u_w_row_bytes,     \
						       uint32_t          u_tile_r,          \
						       uint32_t          u_tile_k,          \
						       uint32_t          u_scale_row_elems, \
						       uint64_t          g_w_exp_stride,    \
						       uint64_t          g_s_exp_stride,    \
						       uint64_t          u_w_exp_stride,    \
						       uint64_t          u_s_exp_stride)    \
{                                                                                           \
	IMPL(sorted_x, g_w, g_s, u_w, u_s, tile_map, tile_count, sorted_act, d_model,       \
	     d_ff_exp, fused_gate_up, g_scale_dtype, g_scale_layout, g_w_row_bytes,         \
	     g_tile_r, g_tile_k, g_scale_row_elems, u_scale_dtype, u_scale_layout,          \
	     u_w_row_bytes, u_tile_r, u_tile_k, u_scale_row_elems, g_w_exp_stride,          \
	     g_s_exp_stride, u_w_exp_stride, u_s_exp_stride);                               \
}

#define DEFINE_FP8_WMMA_DOWN_HIP(NAME, IMPL)                                                \
extern "C" __global__ __launch_bounds__(128) void NAME(const float      *sorted_act,        \
						       const uint8_t    *d_w,               \
						       const uint8_t    *d_s,               \
						       const HipMoeTile *tile_map,          \
						       const uint32_t   *tile_count,        \
						       float            *sorted_out,        \
						       uint32_t          d_ff_exp,          \
						       uint32_t          d_model,           \
						       uint32_t          scale_dtype,       \
						       uint32_t          scale_layout,      \
						       uint32_t          w_row_bytes,       \
						       uint32_t          tile_r,            \
						       uint32_t          tile_k,            \
						       uint32_t          scale_row_elems,   \
						       uint64_t          w_exp_stride,      \
						       uint64_t          s_exp_stride)      \
{                                                                                           \
	IMPL(sorted_act, d_w, d_s, tile_map, tile_count, sorted_out, d_ff_exp, d_model,     \
	     scale_dtype, scale_layout, w_row_bytes, tile_r, tile_k, scale_row_elems,       \
	     w_exp_stride, s_exp_stride);                                                   \
}

#if CINDER_HAS_NATIVE_FP8_WMMA
DEFINE_FP8_WMMA_MATMUL_HIP(matmul_fp8_wmma_fp8, matmul_fp8_wmma_fp8_impl)
#endif
DEFINE_FP8_WMMA_MATMUL_HIP(matmul_fp8_wmma_f16, matmul_fp8_wmma_f16_impl)
#if CINDER_HAS_NATIVE_FP8_WMMA
DEFINE_FP8_WMMA_GATE_UP_HIP(moe_grouped_gate_up_swiglu_fp8_wmma_fp8, moe_grouped_gate_up_fp8_wmma_fp8_impl)
#endif
DEFINE_FP8_WMMA_GATE_UP_HIP(moe_grouped_gate_up_swiglu_fp8_wmma_f16, moe_grouped_gate_up_fp8_wmma_f16_impl)
#if CINDER_HAS_NATIVE_FP8_WMMA
DEFINE_FP8_WMMA_DOWN_HIP(moe_grouped_down_fp8_wmma_fp8, moe_grouped_down_fp8_wmma_fp8_impl)
#endif
DEFINE_FP8_WMMA_DOWN_HIP(moe_grouped_down_fp8_wmma_f16, moe_grouped_down_fp8_wmma_f16_impl)

#undef DEFINE_FP8_WMMA_MATMUL_HIP
#undef DEFINE_FP8_WMMA_GATE_UP_HIP
#undef DEFINE_FP8_WMMA_DOWN_HIP


/* -------------------------------------------------------------------------- */
/* Sparse-block exact GEMV for HeadScreen exact verification                  */
/*   Grid: (grid_blocks * 32, n_tokens, 1), Block: (128, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_fp8_blocks(
	const float    *X,
	const uint8_t  *W,
	const uint8_t  *scales,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        scale_dtype,
	uint32_t        scale_layout,
	uint32_t        w_row_bytes,
	uint32_t        tile_r,
	uint32_t        tile_k,
	uint32_t        scale_row_elems,
	uint32_t        tile_row_phase,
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

	const float   *xt    = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint8_t *w_row = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(w_row_bytes);
	const float    dot   = dot_fp8_wave32(xt, w_row, scales, r, K,
					      scale_dtype, scale_layout,
					      tile_r, tile_k, scale_row_elems,
					      tile_row_phase, lane);
	if (lane == 0u)
		Y[out_idx] = dot;
}
#endif /* CINDER_QUANT_FP8_HIP */
