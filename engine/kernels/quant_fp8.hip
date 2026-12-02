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
 *   Provides 5 extern "C" kernels:
 *     - embed_lookup_fp8
 *     - matmul_fp8_gemv
 *     - matmul_fp8_gemm
 *     - moe_gate_up_swiglu_fp8
 *     - moe_down_weighted_reduce_fp8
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

#endif /* CINDER_QUANT_FP8_HIP */
