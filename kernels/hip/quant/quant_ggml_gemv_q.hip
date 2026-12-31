/*
 * Cinder: kernels/hip/quant/quant_ggml_gemv_q.hip
 *
 * GGML vectorized matmul kernels (Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, NVFP4).
 */
#ifndef CINDER_QUANT_GGML_GEMV_Q_HIP
#define CINDER_QUANT_GGML_GEMV_Q_HIP

#include "hip/core/hip_common.hip"

extern "C" __global__ __launch_bounds__(128) void matmul_q5_0(const float   *X,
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

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_0>(xbase, wr, K, lane) * gs;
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
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
		const float d = read_f16_le(blk);
		const uint32_t qh = read_u32_le(blk + 2u);
		const uint16_t q16 = read_u16_le(blk + 6u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float wlo0 = d * (static_cast<float>((q0 & 0x0Fu) | xh0_0) - 16.0f);
		const float wlo1 = d * (static_cast<float>((q1 & 0x0Fu) | xh0_1) - 16.0f);
		const float whi0 = d * (static_cast<float>((q0 >> 4) | xh1_0) - 16.0f);
		const float whi1 = d * (static_cast<float>((q1 >> 4) | xh1_1) - 16.0f);
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
			const float d = read_f16_le(blk);
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t q = blk[6u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * (static_cast<float>((q & 0x0Fu) | xh0) - 16.0f);
			const float w1 = d * (static_cast<float>((q >> 4) | xh1) - 16.0f);
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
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

extern "C" __global__ __launch_bounds__(128) void matmul_q5_1(const float   *X,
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

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_1>(xbase, wr, K, lane) * gs;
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
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
		const float d = read_f16_le(blk);
		const float m = read_f16_le(blk + 2u);
		const uint32_t qh = read_u32_le(blk + 4u);
		const uint16_t q16 = read_u16_le(blk + 8u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float wlo0 = d * static_cast<float>((q0 & 0x0Fu) | xh0_0) + m;
		const float wlo1 = d * static_cast<float>((q1 & 0x0Fu) | xh0_1) + m;
		const float whi0 = d * static_cast<float>((q0 >> 4) | xh1_0) + m;
		const float whi1 = d * static_cast<float>((q1 >> 4) | xh1_1) + m;
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
			const float d = read_f16_le(blk);
			const float m = read_f16_le(blk + 2u);
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t q = blk[8u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * static_cast<float>((q & 0x0Fu) | xh0) + m;
			const float w1 = d * static_cast<float>((q >> 4) | xh1) + m;
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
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

extern "C" __global__ __launch_bounds__(128) void matmul_q8_0(const float   *X,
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

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q8_0>(xbase, wr, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float wv = read_f16_le(blk) * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane])));
		const uint32_t idx = b * 32u + lane;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + idx], wv, sum[ti]);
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

extern "C" __global__ __launch_bounds__(128) void matmul_q4_k(const float   *X,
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

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q4_K>(xbase, wr, K, lane) * gs;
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
		const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 144ull;
		const float    d      = read_f16_le(blk);
		const float    dmin   = read_f16_le(blk + 2u);
		const uint8_t *scales = blk + 4u;
		const uint8_t *qs     = blk + 16u;
		const uint64_t b_off  = static_cast<uint64_t>(b) * 256ull;

		for (uint32_t j = 0u; j < 4u; j++) {
			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uint8_t qbyte = qs[j * 32u + lane];
			const float w0 = (d * static_cast<float>(sc0)) * static_cast<float>(qbyte & 0x0Fu) -
					 (dmin * static_cast<float>(m0));
			const float w1 = (d * static_cast<float>(sc1)) * static_cast<float>(qbyte >> 4) -
					 (dmin * static_cast<float>(m1));
			const uint64_t idx0 = b_off + j * 64u + lane;
			const uint64_t idx1 = idx0 + 32ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] = fmaf(xt[idx0], w0, fmaf(xt[idx1], w1, sum[ti]));
				}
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

extern "C" __global__ __launch_bounds__(128) void matmul_q5_k(const float   *X,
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

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_K>(xbase, wr, K, lane) * gs;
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
		const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 176ull;
		const float    d      = read_f16_le(blk);
		const float    dmin   = read_f16_le(blk + 2u);
		const uint8_t *scales = blk + 4u;
		const uint8_t *qh     = blk + 16u;
		const uint8_t *qs     = blk + 48u;
		const uint64_t b_off  = static_cast<uint64_t>(b) * 256ull;
		const uint8_t  qhb    = qh[lane];

		uint8_t u1 = 1u;
		uint8_t u2 = 2u;
		for (uint32_t j = 0u; j < 4u; j++) {
			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uint8_t  qbyte = qs[j * 32u + lane];
			const uint32_t q1 = static_cast<uint32_t>(qbyte & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint32_t q2 = static_cast<uint32_t>(qbyte >> 4)    + ((qhb & u2) ? 16u : 0u);
			const float w0 = (d * static_cast<float>(sc0)) * static_cast<float>(q1) -
					 (dmin * static_cast<float>(m0));
			const float w1 = (d * static_cast<float>(sc1)) * static_cast<float>(q2) -
					 (dmin * static_cast<float>(m1));
			const uint64_t idx0 = b_off + j * 64u + lane;
			const uint64_t idx1 = idx0 + 32ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] = fmaf(xt[idx0], w0, fmaf(xt[idx1], w1, sum[ti]));
				}
			}
			u1 <<= 2;
			u2 <<= 2;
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

extern "C" __global__ __launch_bounds__(128) void matmul_q6_k(const float   *X,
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

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q6_K>(xbase, wr, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	const uint32_t is = lane >> 4;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 210ull;
		const uint8_t *ql  = blk;
		const uint8_t *qh  = blk + 128u;
		const int8_t  *sc  = reinterpret_cast<const int8_t *>(blk + 192u);
		const float    d   = read_f16_le(blk + 208u);
		const uint64_t b_off = static_cast<uint64_t>(b) * 256ull;

		for (uint32_t n = 0u; n < 2u; n++) {
			const uint8_t *qlp = ql + n * 64u;
			const uint8_t *qhp = qh + n * 32u;
			const int8_t  *scp = sc + n * 8u;

			const uint8_t ql0 = qlp[lane];
			const uint8_t ql1 = qlp[lane + 32u];
			const uint8_t qhv = qhp[lane];

			const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const float w0 = d * static_cast<float>(scp[is + 0u]) * static_cast<float>(q1);
			const float w1 = d * static_cast<float>(scp[is + 2u]) * static_cast<float>(q2);
			const float w2 = d * static_cast<float>(scp[is + 4u]) * static_cast<float>(q3);
			const float w3 = d * static_cast<float>(scp[is + 6u]) * static_cast<float>(q4);
			const uint64_t base = b_off + n * 128ull + lane;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[base +  0ull] * w0 +
						   xt[base + 32ull] * w1 +
						   xt[base + 64ull] * w2 +
						   xt[base + 96ull] * w3;
				}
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

extern "C" __global__ __launch_bounds__(128) void matmul_nvfp4(const float   *X,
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

	const float gs = (has_gs != 0u) ? gs_buf[0] : 1.0f;
	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_NVFP4>(xbase, wr, K, lane) * gs;
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 6;
	const uint32_t s  = lane >> 3;
	const uint32_t xo = s * 16u + (lane & 7u);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 36ull;
		const float d = ue4m3_to_f32(blk[s]);
		const uint32_t q = blk[4u + lane];
		const float w0 = d * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]);
		const float w1 = d * static_cast<float>(kvalues_nvfp4[q >> 4]);
		const uint64_t idx = static_cast<uint64_t>(b) * 64ull + xo;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				sum[ti] += xt[idx] * w0 + xt[idx + 8ull] * w1;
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

/*
 * K-quant / I-quant dense kernels (Q2_K, Q3_K, IQ3_XXS, IQ3_S, IQ4_XS), same grid and ABI as the other
 * matmul_<ggml> kernels: decode (nt == 1) is the wave32 dot, prefill (nt > 1) decodes the 8 weights a lane
 * owns once per super-block and applies them to up to MATMUL_TILE_T tokens.
 */

#endif /* CINDER_QUANT_GGML_GEMV_Q_HIP */
