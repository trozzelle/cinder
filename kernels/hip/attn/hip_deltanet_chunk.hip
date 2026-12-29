/*
 * Cinder Stage 1B: engine/kernels/hip_deltanet_chunk.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 kernels for
 * 2-stage on-chip-state Chunked WY Gated DeltaNet prefill (C = 32, BV = 32):
 *   1. deltanet_chunk_wy_prep      — exact FP32 Q/K L2-norm, cumulative log-decay G,
 *                                    strictly lower-triangular T, forward-substitution
 *                                    A = (I + T)^-1, and WY factors W, U
 *   2. deltanet_chunk_state_out_k64  /
 *      deltanet_chunk_state_out_k128 — keeps sh_S[K_DIM x 32] in FP32 LDS across all
 *                                    chunks; uses 2x2 Wave32 v_wmma_f32_16x16x16_f16
 *                                    for V_new = U - W S, causal M = tril(Q K^T) * exp(dG),
 *                                    Y_raw = exp(G) (Q S) + M V_new, and state update
 *                                    S = exp(G_{L-1}) S + (exp(G_{L-1}-G) K)^T V_new
 *   3. deltanet_rms_norm_gate      — full-v_dim RMSNorm + SiLU / Sigmoid gate -> y_out
 *
 * All 6 scratch buffers use contiguous head-major [v_heads, n_tokens, ...] layout:
 *   dn_q_norm, dn_k_norm, dn_w : (vh * n_tokens + t) * k_dim + i
 *   dn_u, dn_y_raw             : (vh * n_tokens + t) * v_dim + j
 *   dn_g_cum                   :  vh * n_tokens + t
 *
 * Hardware invariants:
 *   - Wave32 reductions via hip_common.hip helpers (zero raw shuffles).
 *   - Zero PCIe atomics, zero global GPU atomics.
 *   - Per-kernel LDS strictly <= 32 KiB.
 */
#ifndef CINDER_HIP_DELTANET_CHUNK_HIP
#define CINDER_HIP_DELTANET_CHUNK_HIP

#include "hip/core/hip_common.hip"

static constexpr uint32_t DN_CHUNK_C   = 32u;
static constexpr uint32_t DN_CHUNK_BV  = 32u;
static constexpr uint32_t DN_K_LDS     = 129u; /* odd stride for bank-conflict-free K/V LDS */
static constexpr uint32_t DN_A_LDS     = 33u;  /* odd stride for bank-conflict-free A/T LDS */

/* -------------------------------------------------------------------------- */
/* Stage 1: Chunked WY factor preparation (FP32)                              */
/* Grid: (v_heads, n_chunks, 1), Block: 128 (4 wave32s)                       */
/* LDS: 32*129*4 + 2*(32*33*4) + 3*(32*4) = 25,344 B (24.75 KiB <= 32 KiB)    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void deltanet_chunk_wy_prep(
	const float *qkv_conv,
	const float *a_all,
	const float *b_all,
	const float *ssm_dt_bias,
	const float *ssm_a,
	float       *dn_q_norm,
	float       *dn_k_norm,
	float       *dn_w,
	float       *dn_u,
	float       *dn_g_cum,
	uint32_t     n_tokens,
	uint32_t     qkv_dim,
	uint32_t     k_heads,
	uint32_t     v_heads,
	uint32_t     k_dim,
	uint32_t     v_dim,
	uint32_t     n_chunks,
	uint32_t     v_head_interleaved)
{
	const uint32_t vh = blockIdx.x;
	const uint32_t c  = blockIdx.y;
	if (vh >= v_heads || c >= n_chunks || k_dim == 0u || k_dim > 128u || v_dim == 0u)
		return;

	const uint32_t c0 = c * DN_CHUNK_C;
	if (c0 >= n_tokens)
		return;
	const uint32_t L = (n_tokens - c0 < DN_CHUNK_C) ? (n_tokens - c0) : DN_CHUNK_C;

	__shared__ float sh_K[DN_CHUNK_C * DN_K_LDS];
	__shared__ float sh_T[DN_CHUNK_C * DN_A_LDS];
	__shared__ float sh_A[DN_CHUNK_C * DN_A_LDS];
	__shared__ float sh_G[DN_CHUNK_C];
	__shared__ float sh_beta[DN_CHUNK_C];
	__shared__ float sh_beta_eG[DN_CHUNK_C];

	const uint32_t tid           = threadIdx.x;
	const uint32_t warp          = tid >> 5;
	const uint32_t lane          = tid & 31u;
	const uint32_t kh_rep        = (k_heads > 0u && v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
	const uint32_t kh            = (k_heads > 0u)
		? ((v_head_interleaved != 0u) ? ((vh / kh_rep) % k_heads) : (vh % k_heads))
		: 0u;
	const uint64_t qk_total      = static_cast<uint64_t>(k_heads) * k_dim;
	const uint64_t head_tok_base = static_cast<uint64_t>(vh) * n_tokens;
	const float    q_scale       = rsqrtf(static_cast<float>(k_dim));

	/* 1. Cooperatively L2-normalize Q (scaled by 1/sqrt(k_dim)) and K, eps = 1e-6f. */
	for (uint32_t i = warp; i < L; i += 4u) {
		const uint32_t t     = c0 + i;
		const float   *qkv_t = qkv_conv + static_cast<uint64_t>(t) * qkv_dim;
		const float   *qh_in = qkv_t + static_cast<uint64_t>(kh) * k_dim;
		const float   *kh_in = qkv_t + qk_total + static_cast<uint64_t>(kh) * k_dim;

		float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
		float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
		float q_ss  = 0.0f;
		float k_ss  = 0.0f;
#pragma unroll
		for (uint32_t s = 0u; s < 4u; s++) {
			const uint32_t d = lane + s * 32u;
			if (d < k_dim) {
				qv[s] = qh_in[d];
				kv[s] = kh_in[d];
				q_ss  = fmaf(qv[s], qv[s], q_ss);
				k_ss  = fmaf(kv[s], kv[s], k_ss);
			}
		}
		q_ss = wave32_sum_all(q_ss);
		k_ss = wave32_sum_all(k_ss);
		const float q_inv = q_scale * rsqrtf(q_ss + 1e-6f);
		const float k_inv = rsqrtf(k_ss + 1e-6f);

		const uint64_t dst_row  = (head_tok_base + t) * k_dim;
		float         *k_sh_row = sh_K + i * DN_K_LDS;
#pragma unroll
		for (uint32_t s = 0u; s < 4u; s++) {
			const uint32_t d = lane + s * 32u;
			if (d < k_dim) {
				dn_q_norm[dst_row + d] = qv[s] * q_inv;
				const float kn         = kv[s] * k_inv;
				dn_k_norm[dst_row + d] = kn;
				k_sh_row[d]            = kn;
			}
		}
	}

	/* 2. Per-token log-decay g[i] and beta[i] in parallel, then exact prefix sum G[i]. */
	if (tid < DN_CHUNK_C) {
		if (tid < L) {
			const uint32_t t    = c0 + tid;
			const uint64_t idx  = static_cast<uint64_t>(t) * v_heads + vh;
			const float    a_in = a_all[idx] + ssm_dt_bias[vh];
			sh_G[tid]           = ssm_a[vh] * softplus_f32(a_in);
			sh_beta[tid]        = sigmoid_f32(b_all[idx]);
		} else {
			sh_G[tid]    = 0.0f;
			sh_beta[tid] = 0.0f;
		}
	}
	__syncthreads();

	if (tid == 0u) {
		float run = 0.0f;
		for (uint32_t i = 0u; i < L; i++) {
			run += sh_G[i];
			sh_G[i]                          = run;
			sh_beta_eG[i]                    = sh_beta[i] * expf(run);
			dn_g_cum[head_tok_base + c0 + i] = run;
		}
		for (uint32_t i = L; i < DN_CHUNK_C; i++) {
			sh_G[i]       = 0.0f;
			sh_beta_eG[i] = 0.0f;
		}
	}
	__syncthreads();

	/* 3. Strictly lower-triangular T[i, j] = beta[i] * exp(G[i] - G[j]) * (k_i . k_j)
	 *    into sh_T, and initialize sh_A = I. */
	const uint32_t k_dim4 = k_dim & ~3u;
	for (uint32_t i = warp; i < DN_CHUNK_C; i += 4u) {
		sh_A[i * DN_A_LDS + lane] = (i == lane) ? 1.0f : 0.0f;
		float tv = 0.0f;
		if (i < L && lane < i) {
			const float *ki = sh_K + i * DN_K_LDS;
			const float *kj = sh_K + lane * DN_K_LDS;
			float        kd = 0.0f;
			uint32_t     m  = 0u;
			for (; m < k_dim4; m += 4u) {
				kd = fmaf(ki[m + 0u], kj[m + 0u], kd);
				kd = fmaf(ki[m + 1u], kj[m + 1u], kd);
				kd = fmaf(ki[m + 2u], kj[m + 2u], kd);
				kd = fmaf(ki[m + 3u], kj[m + 3u], kd);
			}
			for (; m < k_dim; m++)
				kd = fmaf(ki[m], kj[m], kd);
			tv = sh_beta[i] * expf(sh_G[i] - sh_G[lane]) * kd;
		}
		sh_T[i * DN_A_LDS + lane] = tv;
	}
	__syncthreads();

	/* 4. Exact unit lower-triangular inverse A = (I + T)^-1 by forward substitution.
	 *    sh_T is read-only; sh_A row i is computed from finalized rows 0..i-1. */
	for (uint32_t i = 1u; i < L; i++) {
		if (tid < i) {
			const uint32_t j = tid;
			float          s = 0.0f;
			for (uint32_t m = j; m < i; m++)
				s = fmaf(sh_T[i * DN_A_LDS + m], sh_A[m * DN_A_LDS + j], s);
			sh_A[i * DN_A_LDS + j] = -s;
		}
		__syncthreads();
	}

	/* 5a. W = A * diag(beta * exp(G)) * K -> dn_w[vh, c0..c0+L-1, 0..k_dim-1]. */
	for (uint32_t i = warp; i < L; i += 4u) {
		const float   *ai    = sh_A + i * DN_A_LDS;
		const uint64_t w_row = (head_tok_base + c0 + i) * k_dim;
		for (uint32_t d = lane; d < k_dim; d += 32u) {
			float acc = 0.0f;
			for (uint32_t j = 0u; j <= i; j++)
				acc = fmaf(ai[j] * sh_beta_eG[j], sh_K[j * DN_K_LDS + d], acc);
			dn_w[w_row + d] = acc;
		}
	}
	__syncthreads();

	/* 5b. U = A * diag(beta) * V -> dn_u[vh, c0..c0+L-1, 0..v_dim-1].
	 *     Reuse sh_K to stage tiles of 128 V columns pre-scaled by beta[j]. */
	for (uint32_t v0 = 0u; v0 < v_dim; v0 += 128u) {
		const uint32_t v_tile = (v_dim - v0 < 128u) ? (v_dim - v0) : 128u;
		for (uint32_t j = warp; j < L; j += 4u) {
			const uint32_t t    = c0 + j;
			const float   *v_in = qkv_conv + static_cast<uint64_t>(t) * qkv_dim +
					      2ull * qk_total +
					      static_cast<uint64_t>(vh) * v_dim + v0;
			const float bj       = sh_beta[j];
			float      *v_sh_row = sh_K + j * DN_K_LDS;
			for (uint32_t dv = lane; dv < v_tile; dv += 32u)
				v_sh_row[dv] = bj * v_in[dv];
		}
		__syncthreads();

		for (uint32_t i = warp; i < L; i += 4u) {
			const float   *ai    = sh_A + i * DN_A_LDS;
			const uint64_t u_row = (head_tok_base + c0 + i) * v_dim + v0;
			for (uint32_t dv = lane; dv < v_tile; dv += 32u) {
				float acc = 0.0f;
				for (uint32_t j = 0u; j <= i; j++)
					acc = fmaf(ai[j], sh_K[j * DN_K_LDS + dv], acc);
				dn_u[u_row + dv] = acc;
			}
		}
		if (v0 + 128u < v_dim)
			__syncthreads();
	}
}

/* -------------------------------------------------------------------------- */
/* Stage 2: On-chip-state Chunked WY recurrence & output (gfx1201 WMMA f16)   */
/* Grid: (v_heads, v_dim / 32, 1), Block: 128 (4 wave32s, 2x2 16x16 tiles)    */
/* LDS at K=128: sh_S(16384) + sh_Vnew_T(2304) + sh_A(2304) + sh_B(2304)      */
/*               + sh_M(2304) + 3*G(384) = 25,984 B (25.375 KiB <= 32 KiB)    */
/* -------------------------------------------------------------------------- */

template <uint32_t K_DIM>
__device__ __forceinline__ void dn_stage_row32_f16(gpu_f16     *sh_dst,
						   const float *src_chunk,
						   uint32_t     rows_valid,
						   uint32_t     k0,
						   uint32_t     tid)
{
	/* 128 threads = 16 rows x 8 float4s per pass; 2 passes cover 32 rows.
	 * K_DIM in {64, 128} ensures every row + k0 + kk is 16-byte aligned. */
	const uint32_t r0 = tid >> 3;
	const uint32_t kk = (tid & 7u) << 2;
#pragma unroll
	for (uint32_t p = 0u; p < 2u; p++) {
		const uint32_t r = r0 + p * 16u;
		uint2          w = {0u, 0u};
		if (r < rows_valid) {
			const float4 f = *reinterpret_cast<const float4 *>(
				src_chunk + static_cast<uint64_t>(r) * K_DIM + k0 + kk);
			w.x = wmma_pack2<gpu_f16>(f.x, f.y);
			w.y = wmma_pack2<gpu_f16>(f.z, f.w);
		}
		gpu_memcpy(sh_dst + r * WMMA_LDS + kk, &w, sizeof(w));
	}
}

/* Stage transposed S[k0..k0+31, 0..31]^T -> sh_dst[n, kk] for WMMA B operand
 * (wmma_load_b_16x16 expects B row-major [N, K]). */
__device__ __forceinline__ void dn_stage_s_trans_f16(gpu_f16     *sh_dst,
						     const float *sh_S,
						     uint32_t     k0,
						     uint32_t     tid)
{
#pragma unroll
	for (uint32_t idx = tid; idx < DN_CHUNK_C * DN_CHUNK_BV; idx += 128u) {
		const uint32_t kk = idx >> 5;
		const uint32_t n  = idx & 31u;
		sh_dst[n * WMMA_LDS + kk] =
			gpu_f16_from_f32(sh_S[(k0 + kk) * DN_CHUNK_BV + n]);
	}
}

template <uint32_t K_DIM>
__device__ __forceinline__ void deltanet_chunk_state_out_impl(
	const float *dn_q_norm,
	const float *dn_k_norm,
	const float *dn_w,
	const float *dn_u,
	const float *dn_g_cum,
	uint8_t     *delta_s,
	float       *dn_y_raw,
	uint32_t     n_tokens,
	uint32_t     v_heads,
	uint32_t     v_dim,
	uint32_t     n_chunks,
	uint32_t     state_is_bf16)
{
	const uint32_t vh = blockIdx.x;
	const uint32_t v0 = blockIdx.y * DN_CHUNK_BV;
	if (vh >= v_heads || v0 >= v_dim || n_tokens == 0u || n_chunks == 0u)
		return;

	alignas(16) __shared__ float    sh_S[K_DIM * DN_CHUNK_BV];
	alignas(16) __shared__ gpu_f16 sh_Vnew_T[DN_CHUNK_BV * WMMA_LDS];
	alignas(16) __shared__ gpu_f16 sh_A[DN_CHUNK_C * WMMA_LDS];
	alignas(16) __shared__ gpu_f16 sh_B[DN_CHUNK_C * WMMA_LDS];
	alignas(16) __shared__ gpu_f16 sh_M[DN_CHUNK_C * WMMA_LDS];
	alignas(16) __shared__ float    sh_G[DN_CHUNK_C];
	alignas(16) __shared__ float    sh_eG[DN_CHUNK_C];
	alignas(16) __shared__ float    sh_eLast_G[DN_CHUNK_C];

	const uint32_t tid    = threadIdx.x;
	const uint32_t wave   = tid >> 5;
	const uint32_t lane   = tid & 31u;
	const uint32_t wm     = wave >> 1;
	const uint32_t wn     = wave & 1u;
	const uint32_t m_base = wm * 16u;
	const uint32_t n_base = wn * 16u;

	const uint64_t head_tok_base = static_cast<uint64_t>(vh) * n_tokens;
	const uint64_t head_s_base   = static_cast<uint64_t>(vh) * K_DIM * v_dim;

	/* Load recurrent state slice S[0..K_DIM-1, v0..v0+31] ONCE before chunk loop. */
	for (uint32_t idx = tid; idx < K_DIM * DN_CHUNK_BV; idx += 128u) {
		const uint32_t k = idx >> 5;
		const uint32_t j = idx & 31u;
		sh_S[idx] = (v0 + j < v_dim)
				    ? state_load_f32(delta_s, head_s_base + static_cast<uint64_t>(k) * v_dim + (v0 + j), state_is_bf16)
				    : 0.0f;
	}
	__syncthreads();

	for (uint32_t c = 0u; c < n_chunks; c++) {
		const uint32_t c0 = c * DN_CHUNK_C;
		if (c0 >= n_tokens)
			break;
		const uint32_t L = (n_tokens - c0 < DN_CHUNK_C) ? (n_tokens - c0) : DN_CHUNK_C;

		const float g_last = dn_g_cum[head_tok_base + (c0 + L - 1u)];
		const float e_last = expf(g_last);
		if (tid < DN_CHUNK_C) {
			if (tid < L) {
				const float gi  = dn_g_cum[head_tok_base + (c0 + tid)];
				sh_G[tid]       = gi;
				sh_eG[tid]      = expf(gi);
				sh_eLast_G[tid] = expf(g_last - gi);
			} else {
				sh_G[tid]       = 0.0f;
				sh_eG[tid]      = 0.0f;
				sh_eLast_G[tid] = 0.0f;
			}
		}

		const float *w_chunk = dn_w + (head_tok_base + c0) * K_DIM;
		const float *q_chunk = dn_q_norm + (head_tok_base + c0) * K_DIM;
		const float *k_chunk = dn_k_norm + (head_tok_base + c0) * K_DIM;

		/* 1. V_new[32x32] = U - W @ S -> stored transposed in sh_Vnew_T[col, row]
		 *    (zeros for rows >= L so tail chunks never corrupt Y_raw or S). */
		f32x8 acc_ws = wmma_zero_acc();
		for (uint32_t k0 = 0u; k0 < K_DIM; k0 += 32u) {
			dn_stage_row32_f16<K_DIM>(sh_A, w_chunk, L, k0, tid);
			dn_stage_s_trans_f16(sh_B, sh_S, k0, tid);
			__syncthreads();

			const f16x8 a0 = wmma_load_a_16x16<f16x8>(sh_A, WMMA_LDS, m_base,  0u, lane);
			const f16x8 b0 = wmma_load_b_16x16<f16x8>(sh_B, WMMA_LDS, n_base,  0u, lane);
			acc_ws         = wmma_step(a0, b0, acc_ws);
			const f16x8 a1 = wmma_load_a_16x16<f16x8>(sh_A, WMMA_LDS, m_base, 16u, lane);
			const f16x8 b1 = wmma_load_b_16x16<f16x8>(sh_B, WMMA_LDS, n_base, 16u, lane);
			acc_ws         = wmma_step(a1, b1, acc_ws);
			__syncthreads();
		}

#pragma unroll
		for (uint32_t e = 0u; e < 8u; e++) {
			const uint32_t row  = m_base + wmma_c_row(lane, e);
			const uint32_t col  = n_base + wmma_c_col(lane, e);
			float          vnew = 0.0f;
			if (row < L && v0 + col < v_dim) {
				const float u_val =
					dn_u[(head_tok_base + c0 + row) * v_dim + (v0 + col)];
				vnew = u_val - acc_ws[e];
			}
			sh_Vnew_T[col * WMMA_LDS + row] = gpu_f16_from_f32(vnew);
		}

		/* 2. Fused Q @ K^T (for causal M) and Q @ S (reusing Q in sh_A once per k0).
		 *    sh_B holds row-major K (so A @ B^T = Q @ K^T); sh_M temporarily stages S^T. */
		f32x8 acc_qk = wmma_zero_acc();
		f32x8 acc_qs = wmma_zero_acc();
		for (uint32_t k0 = 0u; k0 < K_DIM; k0 += 32u) {
			dn_stage_row32_f16<K_DIM>(sh_A, q_chunk, L, k0, tid);
			dn_stage_row32_f16<K_DIM>(sh_B, k_chunk, L, k0, tid);
			dn_stage_s_trans_f16(sh_M, sh_S, k0, tid);
			__syncthreads();

			const f16x8 q0  = wmma_load_a_16x16<f16x8>(sh_A, WMMA_LDS, m_base,  0u, lane);
			const f16x8 k0f = wmma_load_b_16x16<f16x8>(sh_B, WMMA_LDS, n_base,  0u, lane);
			const f16x8 s0f = wmma_load_b_16x16<f16x8>(sh_M, WMMA_LDS, n_base,  0u, lane);
			acc_qk          = wmma_step(q0, k0f, acc_qk);
			acc_qs          = wmma_step(q0, s0f, acc_qs);

			const f16x8 q1  = wmma_load_a_16x16<f16x8>(sh_A, WMMA_LDS, m_base, 16u, lane);
			const f16x8 k1f = wmma_load_b_16x16<f16x8>(sh_B, WMMA_LDS, n_base, 16u, lane);
			const f16x8 s1f = wmma_load_b_16x16<f16x8>(sh_M, WMMA_LDS, n_base, 16u, lane);
			acc_qk          = wmma_step(q1, k1f, acc_qk);
			acc_qs          = wmma_step(q1, s1f, acc_qs);
			__syncthreads();
		}

		/* Build causal M[i, j] = (j <= i && i < L) ? (q_i . k_j) * exp(G[i] - G[j]) : 0
		 * and scale acc_qs by exp(G[row]) in-place before adding M @ V_new. */
#pragma unroll
		for (uint32_t e = 0u; e < 8u; e++) {
			const uint32_t row   = m_base + wmma_c_row(lane, e);
			const uint32_t col   = n_base + wmma_c_col(lane, e);
			const float    g_col = sh_G[col];
			float          mv    = 0.0f;
			if (row < L && col <= row)
				mv = acc_qk[e] * expf(sh_G[row] - g_col);
			sh_M[row * WMMA_LDS + col] = gpu_f16_from_f32(mv);
			acc_qs[e] *= sh_eG[row];
		}
		__syncthreads();

		/* 3. Y_raw[32x32] = exp(G) * (Q @ S) + M @ V_new -> dn_y_raw[vh, c0..c0+L-1, v0..v0+31]. */
		const f16x8 m0 = wmma_load_a_16x16<f16x8>(sh_M,      WMMA_LDS, m_base,  0u, lane);
		const f16x8 v0f = wmma_load_b_16x16<f16x8>(sh_Vnew_T, WMMA_LDS, n_base,  0u, lane);
		acc_qs         = wmma_step(m0, v0f, acc_qs);
		const f16x8 m1 = wmma_load_a_16x16<f16x8>(sh_M,      WMMA_LDS, m_base, 16u, lane);
		const f16x8 v1f = wmma_load_b_16x16<f16x8>(sh_Vnew_T, WMMA_LDS, n_base, 16u, lane);
		acc_qs         = wmma_step(m1, v1f, acc_qs);

#pragma unroll
		for (uint32_t e = 0u; e < 8u; e++) {
			const uint32_t row = m_base + wmma_c_row(lane, e);
			const uint32_t col = n_base + wmma_c_col(lane, e);
			if (v0 + col < v_dim && row < L)
				dn_y_raw[(head_tok_base + c0 + row) * v_dim + (v0 + col)] = acc_qs[e];
		}

		/* 4. Update on-chip FP32 sh_S[K_DIM x 32]:
		 *    S = exp(G[L-1]) * S + (diag(exp(G[L-1] - G)) * K)^T @ V_new.
		 *    sh_Vnew_T already holds V_new^T[col, r]; stage K_scaled^T[kk, r] into sh_A. */
		const uint32_t r0 = tid >> 3;
		const uint32_t kk = (tid & 7u) << 2;
		for (uint32_t k0 = 0u; k0 < K_DIM; k0 += 32u) {
#pragma unroll
			for (uint32_t p = 0u; p < 2u; p++) {
				const uint32_t r  = r0 + p * 16u;
				gpu_f16        h0 = gpu_f16_from_f32(0.0f);
				gpu_f16        h1 = gpu_f16_from_f32(0.0f);
				gpu_f16        h2 = gpu_f16_from_f32(0.0f);
				gpu_f16        h3 = gpu_f16_from_f32(0.0f);
				if (r < L) {
					const float  sc = sh_eLast_G[r];
					const float4 f  = *reinterpret_cast<const float4 *>(
						k_chunk + static_cast<uint64_t>(r) * K_DIM + k0 + kk);
					h0 = gpu_f16_from_f32(sc * f.x);
					h1 = gpu_f16_from_f32(sc * f.y);
					h2 = gpu_f16_from_f32(sc * f.z);
					h3 = gpu_f16_from_f32(sc * f.w);
				}
				sh_A[(kk + 0u) * WMMA_LDS + r] = h0;
				sh_A[(kk + 1u) * WMMA_LDS + r] = h1;
				sh_A[(kk + 2u) * WMMA_LDS + r] = h2;
				sh_A[(kk + 3u) * WMMA_LDS + r] = h3;
			}
			__syncthreads();

			f32x8 acc_s;
#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const uint32_t k_row = m_base + wmma_c_row(lane, e);
				const uint32_t col   = n_base + wmma_c_col(lane, e);
				acc_s[e] = e_last * sh_S[(k0 + k_row) * DN_CHUNK_BV + col];
			}

			const f16x8 ka0 = wmma_load_a_16x16<f16x8>(sh_A,      WMMA_LDS, m_base,  0u, lane);
			const f16x8 vb0 = wmma_load_b_16x16<f16x8>(sh_Vnew_T, WMMA_LDS, n_base,  0u, lane);
			acc_s           = wmma_step(ka0, vb0, acc_s);
			const f16x8 ka1 = wmma_load_a_16x16<f16x8>(sh_A,      WMMA_LDS, m_base, 16u, lane);
			const f16x8 vb1 = wmma_load_b_16x16<f16x8>(sh_Vnew_T, WMMA_LDS, n_base, 16u, lane);
			acc_s           = wmma_step(ka1, vb1, acc_s);

#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const uint32_t k_row = m_base + wmma_c_row(lane, e);
				const uint32_t col   = n_base + wmma_c_col(lane, e);
				sh_S[(k0 + k_row) * DN_CHUNK_BV + col] = acc_s[e];
			}
			__syncthreads();
		}
	}

	/* Store final FP32 recurrent state slice ONCE after all chunks complete. */
	for (uint32_t idx = tid; idx < K_DIM * DN_CHUNK_BV; idx += 128u) {
		const uint32_t k = idx >> 5;
		const uint32_t j = idx & 31u;
		if (v0 + j < v_dim)
			state_store_f32(delta_s, head_s_base + static_cast<uint64_t>(k) * v_dim + (v0 + j), sh_S[idx], state_is_bf16);
	}
}

extern "C" __global__ __launch_bounds__(128) void deltanet_chunk_state_out_k64(
	const float *dn_q_norm,
	const float *dn_k_norm,
	const float *dn_w,
	const float *dn_u,
	const float *dn_g_cum,
	uint8_t     *delta_s,
	float       *dn_y_raw,
	uint32_t     n_tokens,
	uint32_t     v_heads,
	uint32_t     v_dim,
	uint32_t     n_chunks,
	uint32_t     state_is_bf16)
{
	deltanet_chunk_state_out_impl<64u>(dn_q_norm, dn_k_norm, dn_w, dn_u, dn_g_cum,
					   delta_s, dn_y_raw, n_tokens, v_heads, v_dim, n_chunks, state_is_bf16);
}

extern "C" __global__ __launch_bounds__(128) void deltanet_chunk_state_out_k128(
	const float *dn_q_norm,
	const float *dn_k_norm,
	const float *dn_w,
	const float *dn_u,
	const float *dn_g_cum,
	uint8_t     *delta_s,
	float       *dn_y_raw,
	uint32_t     n_tokens,
	uint32_t     v_heads,
	uint32_t     v_dim,
	uint32_t     n_chunks,
	uint32_t     state_is_bf16)
{
	deltanet_chunk_state_out_impl<128u>(dn_q_norm, dn_k_norm, dn_w, dn_u, dn_g_cum,
					    delta_s, dn_y_raw, n_tokens, v_heads, v_dim, n_chunks, state_is_bf16);
}

/* -------------------------------------------------------------------------- */
/* Stage 3: Full-v_dim RMSNorm + SiLU / Sigmoid gate                          */
/* Grid: (v_heads, n_tokens, 1), Block: 128 (or any multiple of 32 <= 128)    */
/* LDS: 16 B                                                                  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void deltanet_rms_norm_gate(
	const float *dn_y_raw,
	const float *z_all,
	const float *ssm_norm_w,
	float       *y_out,
	uint32_t     n_tokens,
	uint32_t     inner_dim,
	uint32_t     v_heads,
	uint32_t     v_dim,
	float        rms_eps,
	uint32_t     gate_sigmoid)
{
	const uint32_t vh = blockIdx.x;
	const uint32_t t  = blockIdx.y;
	if (vh >= v_heads || t >= n_tokens || v_dim == 0u)
		return;

	__shared__ float sh_red[4];

	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	const float   *y_raw_row = dn_y_raw + (static_cast<uint64_t>(vh) * n_tokens + t) * v_dim;
	const uint64_t out_base  = static_cast<uint64_t>(t) * inner_dim +
				   static_cast<uint64_t>(vh) * v_dim;
	const float   *z_row = z_all + out_base;
	float         *y_row = y_out + out_base;

	float ss = 0.0f;
	for (uint32_t j = tid; j < v_dim; j += tg_size) {
		const float yv = y_raw_row[j];
		ss             = fmaf(yv, yv, ss);
	}
	ss = wave32_sum(ss);
	if (lane == 0u)
		sh_red[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
		v       = wave32_sum(v);
		if (lane == 0u)
			sh_red[0] = rsqrtf(v / static_cast<float>(v_dim) + rms_eps);
	}
	__syncthreads();

	const float inv = sh_red[0];
	for (uint32_t j = tid; j < v_dim; j += tg_size) {
		const float z_val = z_row[j];
		const float g_val = (gate_sigmoid != 0u) ? sigmoid_f32(z_val) : silu_f32(z_val);
		y_row[j]          = y_raw_row[j] * inv * ssm_norm_w[j] * g_val;
	}
}

#endif /* CINDER_HIP_DELTANET_CHUNK_HIP */
