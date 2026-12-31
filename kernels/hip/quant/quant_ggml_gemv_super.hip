/*
 * Cinder: kernels/hip/quant/quant_ggml_gemv_super.hip
 *
 * GGML Q4_1 / MXFP4 / super-block matmul kernels & sparse-block GEMV for HIP/CUDA.
 */
#ifndef CINDER_QUANT_GGML_GEMV_SUPER_HIP
#define CINDER_QUANT_GGML_GEMV_SUPER_HIP

#include "hip/core/hip_common.hip"

extern "C" __global__ __launch_bounds__(128) void matmul_q4_1(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias,
				       const float   *gs_buf,
				       uint32_t       has_gs)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const float    gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q4_1>(xbase, wr, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 20ull;
		const float d = read_f16_le(blk);
		const float m = read_f16_le(blk + 2u);
		const uint16_t q16 = read_u16_le(blk + 4u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float wlo0 = d * static_cast<float>(q0 & 0x0Fu) + m;
		const float wlo1 = d * static_cast<float>(q1 & 0x0Fu) + m;
		const float whi0 = d * static_cast<float>(q0 >> 4) + m;
		const float whi1 = d * static_cast<float>(q1 >> 4) + m;
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] = fmaf(xlo.x, wlo0, sum[ti]);
				sum[ti] = fmaf(xlo.y, wlo1, sum[ti]);
				sum[ti] = fmaf(xhi.x, whi0, sum[ti]);
				sum[ti] = fmaf(xhi.y, whi1, sum[ti]);
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 20ull;
		const float d = read_f16_le(blk);
		const float m = read_f16_le(blk + 2u);
		const uint8_t q = blk[4u + (lane & 15u)];
		const float w = d * static_cast<float>((lane < 16u) ? (q & 0x0Fu) : (q >> 4)) + m;
		const uint64_t k = static_cast<uint64_t>(b) * 32ull + lane;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + k], w, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]) * gs;
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_mxfp4(const float   *X,
					 const uint8_t *W,
					 const float   *bias,
					 float         *Y,
					 uint32_t       n_tokens,
					 uint32_t       K,
					 uint32_t       R,
					 uint32_t       row_bytes,
					 uint32_t       has_bias,
					 const float   *gs_buf,
					 uint32_t       has_gs)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const float    gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_MXFP4>(xbase, wr, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 17ull;
		const float d = ggml_e8m0_to_fp32_half(blk[0]);
		const uint16_t q16 = read_u16_le(blk + 1u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float wlo0 = d * static_cast<float>(kvalues_nvfp4[q0 & 0x0Fu]);
		const float wlo1 = d * static_cast<float>(kvalues_nvfp4[q1 & 0x0Fu]);
		const float whi0 = d * static_cast<float>(kvalues_nvfp4[q0 >> 4]);
		const float whi1 = d * static_cast<float>(kvalues_nvfp4[q1 >> 4]);
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] = fmaf(xlo.x, wlo0, sum[ti]);
				sum[ti] = fmaf(xlo.y, wlo1, sum[ti]);
				sum[ti] = fmaf(xhi.x, whi0, sum[ti]);
				sum[ti] = fmaf(xhi.y, whi1, sum[ti]);
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 17ull;
		const float d = ggml_e8m0_to_fp32_half(blk[0]);
		const uint8_t q = blk[1u + (lane & 15u)];
		const float w = d * static_cast<float>(kvalues_nvfp4[(lane < 16u) ? (q & 0x0Fu) : (q >> 4)]);
		const uint64_t k = static_cast<uint64_t>(b) * 32ull + lane;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + k], w, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]) * gs;
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

template <uint32_t QTYPE>
__device__ __forceinline__ void matmul_ggml_super_impl(const float   *X,
						       const uint8_t *W,
						       const float   *bias,
						       float         *Y,
						       uint32_t       n_tokens,
						       uint32_t       K,
						       uint32_t       R,
						       uint32_t       row_bytes,
						       uint32_t       has_bias,
						       const float   *gs_buf,
						       uint32_t       has_gs)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt    = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64   = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr    = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const float    gs    = (has_gs != 0u) ? gs_buf[0] : 1.0f;

	if (nt == 1u) {
		float total = dot_quant_row_wave32<QTYPE>(xbase, wr, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		float w[8];
		ggml_lane_decode8<QTYPE>(wr + static_cast<uint64_t>(b) * kSuperBlockBytes<QTYPE>, lane, w);
		const uint64_t b_off = static_cast<uint64_t>(b) << 8;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				float xv[8];
				ggml_lane_load_x8<QTYPE>(xbase + static_cast<uint64_t>(ti) * K64 + b_off, lane, xv);
#pragma unroll
				for (uint32_t s = 0u; s < 8u; s++)
					sum[ti] = fmaf(xv[s], w[s], sum[ti]);
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]) * gs;
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

#define DEFINE_MATMUL_GGML_SUPER_HIP(NAME, QTYPE)                                   \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
				const uint8_t *W,                                   \
				const float   *bias,                                \
				float         *Y,                                   \
				uint32_t       n_tokens,                            \
				uint32_t       K,                                   \
				uint32_t       R,                                   \
				uint32_t       row_bytes,                           \
				uint32_t       has_bias,                            \
				const float   *gs_buf,                              \
				uint32_t       has_gs)                              \
{                                                                                   \
	matmul_ggml_super_impl<QTYPE>(X, W, bias, Y, n_tokens, K, R, row_bytes,     \
				      has_bias, gs_buf, has_gs);                    \
}

DEFINE_MATMUL_GGML_SUPER_HIP(matmul_q2_k,    GGML_Q2_K)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_q3_k,    GGML_Q3_K)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq3_s,   GGML_IQ3_S)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq4_xs,  GGML_IQ4_XS)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq2_xxs, GGML_IQ2_XXS)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq2_xs,  GGML_IQ2_XS)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq1_s,   GGML_IQ1_S)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq2_s,   GGML_IQ2_S)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq1_m,   GGML_IQ1_M)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_tq1_0,   GGML_TQ1_0)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_tq2_0,   GGML_TQ2_0)

#undef DEFINE_MATMUL_GGML_SUPER_HIP

/* -------------------------------------------------------------------------- */
/* Sparse-block exact GEMV for HeadScreen exact verification                  */
/*   Grid: (grid_blocks * 32, n_tokens, 1), Block: (128, 1, 1)                */
/*   128 rows/block split across 32 sub-tiles * 4 wave32 warps/WG.            */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_ggml_blocks(
	const float    *X,
	const uint8_t  *W,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        qtype,
	uint32_t        row_bytes,
	uint32_t        y_stride_floats,
	uint32_t        n_blocks,
	const uint8_t  *block_flags,
	const uint32_t *block_ids,
	const uint32_t *block_counts,
	uint32_t        max_hot_blocks,
	uint32_t        use_ids,
	const float    *gs_buf,
	uint32_t        has_gs)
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

	const float   *xt  = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint8_t *wr  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const float    gs  = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	const float    dot = dot_quant_row_any(qtype, xt, wr, K, lane) * gs;
	if (lane == 0u)
		Y[out_idx] = dot;
}

#endif /* CINDER_QUANT_GGML_GEMV_SUPER_HIP */
