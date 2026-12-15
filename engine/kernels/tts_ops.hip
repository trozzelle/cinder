/*
 * Cinder: engine/kernels/tts_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 kernels for Qwen3-TTS
 * 12 Hz speech synthesis (Talker, CodePredictor, and 12 Hz Speech Tokenizer
 * Decoder in engine/tts_hip.cpp), included by r9700_ops.hip.
 *
 * Hardware invariants:
 *   - Zero PCIe/system atomics
 *   - Wave32 reductions exclusively via hip_common.hip helpers (wave32_sum /
 *     wave32_sum_all); zero raw __shfl_down / __shfl_xor calls
 *   - No duplicated helpers from hip_common.hip or hip_wmma.hip
 *   - Trailing __syncthreads() in shared-memory reductions to prevent WAR races
 *   - Lean register/LDS footprint for 0 scratch across all gfx1201 kernels
 */
#ifndef CINDER_TTS_OPS_HIP
#define CINDER_TTS_OPS_HIP

#include "hip_common.hip"
#include "hip_wmma.hip"

static constexpr uint32_t TTS_ATTN_MAX_HEAD_DIM = 256u;
static constexpr uint32_t TTS_ATTN_DIMS_PER_LANE = TTS_ATTN_MAX_HEAD_DIM / 32u;
static constexpr uint32_t TTS_ATTN_WAVES = 8u;

/* Sum across 256 threads (8 wave32 warps); every thread receives the total. */
__device__ __forceinline__ float tts_block_sum256(float v, float *sh)
{
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t warp = threadIdx.x >> 5;
	v = wave32_sum(v);
	if (lane == 0u)
		sh[warp] = v;
	__syncthreads();
	if (warp == 0u) {
		float s = (lane < 8u) ? sh[lane] : 0.0f;
		s = wave32_sum(s);
		if (lane == 0u)
			sh[0] = s;
	}
	__syncthreads();
	const float total = sh[0];
	__syncthreads();
	return total;
}

/* Load up to 16 consecutive u16 elements at p, zero-padding past avail. */
__device__ __forceinline__ void tts_ld_u16x16(const uint16_t *p, uint32_t avail, uint32_t (&pk)[8])
{
	if (avail >= 16u && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
		const uint32_t *p32 = reinterpret_cast<const uint32_t *>(p);
#pragma unroll
		for (uint32_t j = 0u; j < 8u; j++)
			pk[j] = p32[j];
	} else {
#pragma unroll
		for (uint32_t j = 0u; j < 8u; j++) {
			const uint32_t lo = (2u * j < avail) ? p[2u * j] : 0u;
			const uint32_t hi = (2u * j + 1u < avail) ? p[2u * j + 1u] : 0u;
			pk[j] = lo | (hi << 16);
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Per-row RMSNorm (FP32 activations & weights; in-place safe)                */
/*   Grid: (n_rows, 1, 1), Block: (256, 1, 1)                                 */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_rmsnorm_f32(const float *x, const float *w,
                                                                  float *out, uint32_t n_rows,
                                                                  uint32_t dim, float eps)
{
	__shared__ float sh[8];
	const uint32_t r = blockIdx.x;
	if (r >= n_rows || dim == 0u)
		return;

	const float *xi = x + static_cast<uint64_t>(r) * dim;
	float *yo = out + static_cast<uint64_t>(r) * dim;

	float ss = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += 256u) {
		const float v = xi[i];
		ss = fmaf(v, v, ss);
	}
	const float inv = rsqrtf(tts_block_sum256(ss, sh) / static_cast<float>(dim) + eps);

	for (uint32_t i = threadIdx.x; i < dim; i += 256u)
		yo[i] = xi[i] * inv * w[i];
}

/* -------------------------------------------------------------------------- */
/* Per-head optional RMSNorm + interleaved/NeoX RoPE + K_cache store          */
/*   Grid: (n_tokens, n_heads + n_kv_heads, 1), Block: (256, 1, 1)            */
/*   head_dim <= TTS_ATTN_MAX_HEAD_DIM (256)                                  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_qk_norm_rope_f32(
	float *Q, const float *K, float *K_cache, const float *q_norm_w, const float *k_norm_w,
	const float *inv_freq, uint32_t n_tokens, uint32_t start_pos, uint32_t n_heads,
	uint32_t n_kv_heads, uint32_t head_dim, float eps, uint32_t interleaved)
{
	__shared__ float sh_red[8];
	__shared__ float sh_vec[TTS_ATTN_MAX_HEAD_DIM];

	const uint32_t t = blockIdx.x;
	const uint32_t h_all = blockIdx.y;
	const uint32_t tid = threadIdx.x;
	if (t >= n_tokens || h_all >= n_heads + n_kv_heads || head_dim == 0u ||
	    head_dim > TTS_ATTN_MAX_HEAD_DIM) {
		return;
	}

	const bool is_q = (h_all < n_heads);
	const uint32_t h = is_q ? h_all : (h_all - n_heads);
	const float *src = is_q ? (Q + (static_cast<uint64_t>(t) * n_heads + h) * head_dim)
	                        : (K + (static_cast<uint64_t>(t) * n_kv_heads + h) * head_dim);
	float *dst = is_q ? (Q + (static_cast<uint64_t>(t) * n_heads + h) * head_dim)
	                  : (K_cache +
	                     (static_cast<uint64_t>(start_pos + t) * n_kv_heads + h) * head_dim);
	const float *nw = is_q ? q_norm_w : k_norm_w;

	float v = (tid < head_dim) ? src[tid] : 0.0f;
	if (nw != nullptr) {
		const float ss = (tid < head_dim) ? (v * v) : 0.0f;
		const float inv =
			rsqrtf(tts_block_sum256(ss, sh_red) / static_cast<float>(head_dim) + eps);
		if (tid < head_dim)
			v = v * inv * nw[tid];
	}
	if (tid < head_dim)
		sh_vec[tid] = v;
	__syncthreads();

	const uint32_t half = head_dim >> 1;
	if (tid < half) {
		const uint32_t i0 = (interleaved != 0u) ? (2u * tid) : tid;
		const uint32_t i1 = (interleaved != 0u) ? (2u * tid + 1u) : (tid + half);
		const float ang = static_cast<float>(start_pos + t) * inv_freq[tid];
		const float c = cosf(ang);
		const float s = sinf(ang);
		const float x0 = sh_vec[i0];
		const float x1 = sh_vec[i1];
		dst[i0] = x0 * c - x1 * s;
		dst[i1] = x0 * s + x1 * c;
	}
}

/* -------------------------------------------------------------------------- */
/* FP16 Linear GEMM (M >= 1): C[M, N] = A[M, K] * B[N, K]^T (+ bias / res)    */
/*   Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (128, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void tts_gemm_f16(const float *A, const uint16_t *B,
                                                               const float *bias, float *C,
                                                               uint32_t M, uint32_t N, uint32_t K,
                                                               uint32_t has_bias,
                                                               uint32_t add_residual)
{
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (M == 0u || N == 0u || K == 0u || n0 >= N || m0 >= M)
		return;

	const uint32_t rows_valid = (M - m0 < WMMA_BM) ? (M - m0) : WMMA_BM;
	float *C_tile = C + static_cast<uint64_t>(m0) * N;

	hip_wmma_gemm_block_epi<gpu_f16>(
		A + static_cast<uint64_t>(m0) * K, rows_valid, K,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			const uint32_t row = tid >> 1;
			const uint32_t kh = tid & 1u;
			gpu_f16 *dst = sh_B + row * WMMA_LDS + kh * 16u;
			const uint32_t n = n0 + row;
			const uint32_t kb = k0 + kh * 16u;
			if (n >= N || kb >= K) {
				wmma_zero16<gpu_f16>(dst);
				return;
			}
			uint32_t pk[8];
			tts_ld_u16x16(B + static_cast<uint64_t>(n) * K + kb, K - kb, pk);
			wmma_store_pk16<gpu_f16>(dst, pk);
		},
		[&](const f32x8(&c)[2][2], uint32_t wave, uint32_t lane) {
			const uint32_t wm = wave >> 1;
			const uint32_t wn = wave & 1u;
#pragma unroll
			for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
				for (uint32_t fj = 0u; fj < 2u; fj++) {
					const uint32_t col_base = n0 + wn * 32u + fj * 16u;
					const uint32_t row_base = wm * 32u + fi * 16u;
#pragma unroll
					for (uint32_t e = 0u; e < 8u; e++) {
						const uint32_t col = col_base + wmma_c_col(lane, e);
						const uint32_t row = row_base + wmma_c_row(lane, e);
						if (col < N && row < rows_valid) {
							float val = c[fi][fj][e];
							if (has_bias != 0u && bias != nullptr)
								val += bias[col];
							float *dst =
								C_tile +
								static_cast<uint64_t>(row) * N +
								col;
							*dst = (add_residual != 0u) ? (*dst + val)
						                                    : val;
						}
					}
				}
			}
		});
}

/* -------------------------------------------------------------------------- */
/* FP16 Linear GEMV (M = 1): y[N] = x[K] * B[N, K]^T (+ bias / residual)      */
/*   Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1)                            */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_gemv_f16(const float *x, const uint16_t *B,
                                                               const float *bias, float *y,
                                                               uint32_t N, uint32_t K,
                                                               uint32_t has_bias,
                                                               uint32_t add_residual)
{
	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t n = blockIdx.x * 8u + warp;
	if (n >= N || K == 0u)
		return;

	const uint16_t *w = B + static_cast<uint64_t>(n) * K;
	float acc = 0.0f;
	for (uint32_t k = lane; k < K; k += 32u)
		acc = fmaf(x[k], f16_bits_to_f32(w[k]), acc);

	acc = wave32_sum(acc);
	if (lane == 0u) {
		float val = acc;
		if (has_bias != 0u && bias != nullptr)
			val += bias[n];
		y[n] = (add_residual != 0u) ? (y[n] + val) : val;
	}
}

/* -------------------------------------------------------------------------- */
/* FP32 Linear GEMM (M >= 1): C[M, N] = A[M, K] * B[N, K]^T (+ bias / res)    */
/*   32 x 32 x 16 tiled FP32 FMA for 12 Hz Decoder precision (< 5e-4)         */
/*   Grid: (ceil(N / 32), ceil(M / 32), 1), Block: (256, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_gemm_f32(const float *A, const float *B,
                                                               const float *bias, float *C,
                                                               uint32_t M, uint32_t N, uint32_t K,
                                                               uint32_t has_bias,
                                                               uint32_t add_residual)
{
	__shared__ float sh_A[32][17];
	__shared__ float sh_B[32][17];

	const uint32_t n0 = blockIdx.x * 32u;
	const uint32_t m0 = blockIdx.y * 32u;
	const uint32_t tid = threadIdx.x;
	if (M == 0u || N == 0u || K == 0u || n0 >= N || m0 >= M)
		return;

	const uint32_t ty = tid >> 4;
	const uint32_t tx = tid & 15u;

	float c00 = 0.0f;
	float c01 = 0.0f;
	float c10 = 0.0f;
	float c11 = 0.0f;

	for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
		const uint32_t r0 = tid >> 4;
		const uint32_t kc = tid & 15u;
		const uint32_t kk = k0 + kc;
		const uint32_t r1 = r0 + 16u;

		sh_A[r0][kc] =
			(m0 + r0 < M && kk < K) ? A[static_cast<uint64_t>(m0 + r0) * K + kk] : 0.0f;
		sh_A[r1][kc] =
			(m0 + r1 < M && kk < K) ? A[static_cast<uint64_t>(m0 + r1) * K + kk] : 0.0f;
		sh_B[r0][kc] =
			(n0 + r0 < N && kk < K) ? B[static_cast<uint64_t>(n0 + r0) * K + kk] : 0.0f;
		sh_B[r1][kc] =
			(n0 + r1 < N && kk < K) ? B[static_cast<uint64_t>(n0 + r1) * K + kk] : 0.0f;
		__syncthreads();

#pragma unroll
		for (uint32_t k = 0u; k < 16u; k++) {
			const float a0 = sh_A[2u * ty][k];
			const float a1 = sh_A[2u * ty + 1u][k];
			const float b0 = sh_B[2u * tx][k];
			const float b1 = sh_B[2u * tx + 1u][k];
			c00 = fmaf(a0, b0, c00);
			c01 = fmaf(a0, b1, c01);
			c10 = fmaf(a1, b0, c10);
			c11 = fmaf(a1, b1, c11);
		}
		__syncthreads();
	}

	const uint32_t rm0 = m0 + 2u * ty;
	const uint32_t rm1 = rm0 + 1u;
	const uint32_t cn0 = n0 + 2u * tx;
	const uint32_t cn1 = cn0 + 1u;
	const float bv0 = (has_bias != 0u && bias != nullptr && cn0 < N) ? bias[cn0] : 0.0f;
	const float bv1 = (has_bias != 0u && bias != nullptr && cn1 < N) ? bias[cn1] : 0.0f;

	if (rm0 < M && cn0 < N) {
		float *dst = C + static_cast<uint64_t>(rm0) * N + cn0;
		const float v = c00 + bv0;
		*dst = (add_residual != 0u) ? (*dst + v) : v;
	}
	if (rm0 < M && cn1 < N) {
		float *dst = C + static_cast<uint64_t>(rm0) * N + cn1;
		const float v = c01 + bv1;
		*dst = (add_residual != 0u) ? (*dst + v) : v;
	}
	if (rm1 < M && cn0 < N) {
		float *dst = C + static_cast<uint64_t>(rm1) * N + cn0;
		const float v = c10 + bv0;
		*dst = (add_residual != 0u) ? (*dst + v) : v;
	}
	if (rm1 < M && cn1 < N) {
		float *dst = C + static_cast<uint64_t>(rm1) * N + cn1;
		const float v = c11 + bv1;
		*dst = (add_residual != 0u) ? (*dst + v) : v;
	}
}

/* -------------------------------------------------------------------------- */
/* SwiGLU: out[i] = silu(gate[i]) * up[i] (in-place safe on gate/out)         */
/*   Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_swiglu_f32(const float *gate, const float *up,
                                                                 float *out, uint64_t total_elems)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total_elems)
		return;
	out[gid] = silu_f32(gate[gid]) * up[gid];
}

/* -------------------------------------------------------------------------- */
/* Causal GQA with optional sliding_window (FP32 online softmax)              */
/*   Grid: (n_tokens, n_heads, 1), Block: (256, 1, 1)                         */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_gqa_attn_f32(
	const float *Q, const float *K_cache, const float *V_cache, float *O, uint32_t n_tokens,
	uint32_t start_pos, uint32_t kv_len, uint32_t n_heads, uint32_t n_kv_heads,
	uint32_t head_dim, uint32_t sliding_window)
{
	const uint32_t qt = blockIdx.x;
	const uint32_t h = blockIdx.y;
	if (qt >= n_tokens || h >= n_heads || n_kv_heads == 0u || kv_len == 0u || head_dim == 0u ||
	    head_dim > TTS_ATTN_MAX_HEAD_DIM) {
		return;
	}

	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t group_size = n_heads / n_kv_heads;
	const uint32_t kh = h / group_size;
	const uint64_t q_stride = static_cast<uint64_t>(n_heads) * head_dim;
	const uint64_t kv_stride = static_cast<uint64_t>(n_kv_heads) * head_dim;
	const float scale = rsqrtf(static_cast<float>(head_dim));

	const uint32_t q_pos = start_pos + qt;
	const uint32_t min_ki = (sliding_window > 0u && q_pos >= sliding_window)
	                                ? (q_pos + 1u - sliding_window)
	                                : 0u;
	const uint32_t q_lim = q_pos + 1u;
	const uint32_t max_ki = (q_lim < kv_len) ? q_lim : kv_len;

	float *oh = O + static_cast<uint64_t>(qt) * q_stride + static_cast<uint64_t>(h) * head_dim;
	if (min_ki >= max_ki) {
		for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x)
			oh[d] = 0.0f;
		return;
	}

	const float *qh =
		Q + static_cast<uint64_t>(qt) * q_stride + static_cast<uint64_t>(h) * head_dim;

	float qreg[TTS_ATTN_DIMS_PER_LANE];
	float acc[TTS_ATTN_DIMS_PER_LANE];
#pragma unroll
	for (uint32_t j = 0u; j < TTS_ATTN_DIMS_PER_LANE; j++) {
		const uint32_t d = lane + 32u * j;
		qreg[j] = (d < head_dim) ? qh[d] : 0.0f;
		acc[j] = 0.0f;
	}

	float m = -INFINITY;
	float l = 0.0f;
	for (uint32_t kt = min_ki + warp; kt < max_ki; kt += TTS_ATTN_WAVES) {
		const float *kr = K_cache + static_cast<uint64_t>(kt) * kv_stride +
		                  static_cast<uint64_t>(kh) * head_dim;
		const float *vr = V_cache + static_cast<uint64_t>(kt) * kv_stride +
		                  static_cast<uint64_t>(kh) * head_dim;

		float dot = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < TTS_ATTN_DIMS_PER_LANE; j++) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim)
				dot = fmaf(qreg[j], kr[d], dot);
		}
		const float s = wave32_sum_all(dot) * scale;

		const float m_new = fmaxf(m, s);
		const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
		const float p = expf(s - m_new);
		l = l * alpha + p;
#pragma unroll
		for (uint32_t j = 0u; j < TTS_ATTN_DIMS_PER_LANE; j++) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim)
				acc[j] = acc[j] * alpha + p * vr[d];
		}
		m = m_new;
	}

	__shared__ float sh_m[TTS_ATTN_WAVES];
	__shared__ float sh_l[TTS_ATTN_WAVES];
	__shared__ float sh_acc[TTS_ATTN_WAVES][TTS_ATTN_MAX_HEAD_DIM];
	if (lane == 0u) {
		sh_m[warp] = m;
		sh_l[warp] = l;
	}
#pragma unroll
	for (uint32_t j = 0u; j < TTS_ATTN_DIMS_PER_LANE; j++) {
		const uint32_t d = lane + 32u * j;
		if (d < head_dim)
			sh_acc[warp][d] = acc[j];
	}
	__syncthreads();

	float m_all = -INFINITY;
	for (uint32_t w = 0u; w < TTS_ATTN_WAVES; w++) {
		if (sh_l[w] > 0.0f)
			m_all = fmaxf(m_all, sh_m[w]);
	}

	float l_all = 0.0f;
	for (uint32_t w = 0u; w < TTS_ATTN_WAVES; w++) {
		if (sh_l[w] > 0.0f)
			l_all += sh_l[w] * expf(sh_m[w] - m_all);
	}
	const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

	for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
		float a = 0.0f;
		for (uint32_t w = 0u; w < TTS_ATTN_WAVES; w++) {
			if (sh_l[w] > 0.0f)
				a += sh_acc[w][d] * expf(sh_m[w] - m_all);
		}
		oh[d] = a * inv_l;
	}
}

/* -------------------------------------------------------------------------- */
/* LayerScale residual add: dst[r, c] += src[r, c] * scale[c]                 */
/*   Grid: (ceil(n_rows * dim / 256), 1, 1), Block: (256, 1, 1)               */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_layer_scale_add_f32(
	float *dst, const float *src, const float *scale, uint32_t n_rows, uint32_t dim)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_rows) * dim;
	if (gid >= total || dim == 0u)
		return;
	const uint32_t c = static_cast<uint32_t>(gid % dim);
	const float s = (scale != nullptr) ? scale[c] : 1.0f;
	dst[gid] += src[gid] * s;
}

/* -------------------------------------------------------------------------- */
/* RVQ codebook lookup: first_out[T, vq_dim] & summed rest_out[T, vq_dim]     */
/*   Grid: (ceil(n_frames * vq_dim / 256), 1, 1), Block: (256, 1, 1)          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_rvq_lookup_f32(
	const int32_t *codes, const float *first_cb, const float *rest_cbs, float *first_out,
	float *rest_out, uint32_t n_frames, uint32_t n_groups, uint32_t codebook_size,
	uint32_t vq_dim)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_frames) * vq_dim;
	if (gid >= total || vq_dim == 0u || n_groups == 0u)
		return;

	const uint32_t t = static_cast<uint32_t>(gid / vq_dim);
	const uint32_t d = static_cast<uint32_t>(gid % vq_dim);
	const int32_t *frame = codes + static_cast<uint64_t>(t) * n_groups;

	const uint32_t c0 = static_cast<uint32_t>(frame[0]);
	first_out[gid] = first_cb[static_cast<uint64_t>(c0) * vq_dim + d];

	float acc = 0.0f;
	for (uint32_t g = 1u; g < n_groups; g++) {
		const uint32_t cg = static_cast<uint32_t>(frame[g]);
		const uint64_t idx =
			(static_cast<uint64_t>(g - 1u) * codebook_size + cg) * vq_dim + d;
		acc += rest_cbs[idx];
	}
	rest_out[gid] = acc;
}

/* -------------------------------------------------------------------------- */
/* 2D tiled transpose: out[cols, rows] = in[rows, cols]^T                     */
/*   Grid: (ceil(cols / 16), ceil(rows / 16), 1), Block: (256, 1, 1)          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_transpose_f32(const float *in, float *out,
                                                                    uint32_t rows, uint32_t cols)
{
	__shared__ float sh[16][17];
	const uint32_t ty = threadIdx.x >> 4;
	const uint32_t tx = threadIdx.x & 15u;
	const uint32_t r = blockIdx.y * 16u + ty;
	const uint32_t c = blockIdx.x * 16u + tx;

	if (r < rows && c < cols)
		sh[ty][tx] = in[static_cast<uint64_t>(r) * cols + c];
	__syncthreads();

	const uint32_t tr = blockIdx.x * 16u + ty;
	const uint32_t tc = blockIdx.y * 16u + tx;
	if (tr < cols && tc < rows)
		out[static_cast<uint64_t>(tr) * rows + tc] = sh[tx][ty];
}

/* -------------------------------------------------------------------------- */
/* CausalConv1d: in [groups * in_ch_per_grp, T] -> out [out_ch, T]            */
/*   left_pad = (ksize - 1) * dilation; optional residual add                 */
/*   Grid: (ceil(T / 256), out_ch, 1), Block: (256, 1, 1)                     */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_causal_conv1d_f32(
	const float *in, const float *w, const float *b, float *out, uint32_t in_ch_per_grp,
	uint32_t out_ch, uint32_t T, uint32_t ksize, uint32_t dilation, uint32_t groups,
	uint32_t add_residual)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t o = blockIdx.y;
	if (t >= T || o >= out_ch || groups == 0u || ksize == 0u)
		return;

	const uint32_t out_per_grp = out_ch / groups;
	const uint32_t g = o / out_per_grp;
	const uint32_t ic_base = g * in_ch_per_grp;
	const float *wo = w + static_cast<uint64_t>(o) * in_ch_per_grp * ksize;

	float acc = (b != nullptr) ? b[o] : 0.0f;
	for (uint32_t ic = 0u; ic < in_ch_per_grp; ic++) {
		const float *xin = in + static_cast<uint64_t>(ic_base + ic) * T;
		const float *wic = wo + static_cast<uint64_t>(ic) * ksize;
		for (uint32_t k = 0u; k < ksize; k++) {
			const int64_t in_t =
				static_cast<int64_t>(t) - static_cast<int64_t>(ksize - 1u - k) *
								  static_cast<int64_t>(dilation);
			if (in_t >= 0 && in_t < static_cast<int64_t>(T))
				acc = fmaf(xin[in_t], wic[k], acc);
		}
	}

	float *dst = out + static_cast<uint64_t>(o) * T + t;
	*dst = (add_residual != 0u) ? (*dst + acc) : acc;
}

/* -------------------------------------------------------------------------- */
/* CausalConvTranspose1d: in [in_ch, T_in] -> out [out_ch, T_out]             */
/*   T_out = (T_in - 1) * stride + ksize - right_trim                         */
/*   Grid: (ceil(T_out / 256), out_ch, 1), Block: (256, 1, 1)                 */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_causal_conv_transpose1d_f32(
	const float *in, const float *w, const float *b, float *out, uint32_t in_ch,
	uint32_t out_ch, uint32_t T_in, uint32_t T_out, uint32_t ksize, uint32_t stride)
{
	const uint32_t t_out = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t o = blockIdx.y;
	if (t_out >= T_out || o >= out_ch || stride == 0u || ksize == 0u)
		return;

	float acc = (b != nullptr) ? b[o] : 0.0f;
	const uint32_t k0 = t_out % stride;
	for (uint32_t k = k0; k < ksize; k += stride) {
		if (k > t_out)
			break;
		const uint32_t t_in = (t_out - k) / stride;
		if (t_in >= T_in)
			continue;
		for (uint32_t ic = 0u; ic < in_ch; ic++) {
			const float xv = in[static_cast<uint64_t>(ic) * T_in + t_in];
			const float wv = w[(static_cast<uint64_t>(ic) * out_ch + o) * ksize + k];
			acc = fmaf(xv, wv, acc);
		}
	}
	out[static_cast<uint64_t>(o) * T_out + t_out] = acc;
}

/* -------------------------------------------------------------------------- */
/* SnakeBeta: y = x + sin^2(exp(alpha) * x) / (exp(beta) + 1e-9)              */
/*   Grid: (ceil(T / 256), C, 1), Block: (256, 1, 1)                          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_snake_beta_f32(const float *in,
                                                                     const float *alpha,
                                                                     const float *beta, float *out,
                                                                     uint32_t C, uint32_t T)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	if (t >= T || c >= C)
		return;

	const float a = expf(alpha[c]);
	const float inv_b = 1.0f / (expf(beta[c]) + 1e-9f);
	const uint64_t idx = static_cast<uint64_t>(c) * T + t;
	const float x = in[idx];
	const float s = sinf(a * x);
	out[idx] = x + (s * s) * inv_b;
}

/* -------------------------------------------------------------------------- */
/* Channel LayerNorm: in_ct[C, T] -> out_tc[T, C]                             */
/*   Grid: (T, 1, 1), Block: (256, 1, 1)                                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_layernorm_f32(const float *in_ct,
                                                                    const float *w, const float *b,
                                                                    float *out_tc, uint32_t C,
                                                                    uint32_t T, float eps)
{
	__shared__ float sh[8];
	const uint32_t t = blockIdx.x;
	if (t >= T || C == 0u)
		return;

	float s = 0.0f;
	for (uint32_t c = threadIdx.x; c < C; c += 256u)
		s += in_ct[static_cast<uint64_t>(c) * T + t];
	const float mean = tts_block_sum256(s, sh) / static_cast<float>(C);

	float ss = 0.0f;
	for (uint32_t c = threadIdx.x; c < C; c += 256u) {
		const float d = in_ct[static_cast<uint64_t>(c) * T + t] - mean;
		ss = fmaf(d, d, ss);
	}
	const float inv = rsqrtf(tts_block_sum256(ss, sh) / static_cast<float>(C) + eps);

	float *yt = out_tc + static_cast<uint64_t>(t) * C;
	for (uint32_t c = threadIdx.x; c < C; c += 256u) {
		const float v = (in_ct[static_cast<uint64_t>(c) * T + t] - mean) * inv;
		yt[c] = v * w[c] + b[c];
	}
}

/* -------------------------------------------------------------------------- */
/* Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))) (in-place safe)               */
/*   Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_gelu_exact_f32(const float *in, float *out,
                                                                     uint64_t total_elems)
{
	constexpr float kInvSqrt2 = 0.70710678118654752440f;
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total_elems)
		return;
	const float x = in[gid];
	out[gid] = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

/* -------------------------------------------------------------------------- */
/* ConvNeXt gamma-scaled residual add: dst_ct[c, t] += gamma[c] * src_tc[t,c] */
/*   Grid: (ceil(T / 256), C, 1), Block: (256, 1, 1)                          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_gamma_res_add_f32(float *dst_ct,
                                                                        const float *src_tc,
                                                                        const float *gamma,
                                                                        uint32_t C, uint32_t T)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	if (t >= T || c >= C)
		return;
	dst_ct[static_cast<uint64_t>(c) * T + t] +=
		gamma[c] * src_tc[static_cast<uint64_t>(t) * C + c];
}

/* -------------------------------------------------------------------------- */
/* Clamp: out[i] = clamp(in[i], lo, hi) (in-place safe)                       */
/*   Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_clamp_f32(const float *in, float *out,
                                                                uint64_t total_elems, float lo,
                                                                float hi)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total_elems)
		return;
	float v = in[gid];
	if (v < lo)
		v = lo;
	else if (v > hi)
		v = hi;
	out[gid] = v;
}

#endif /* CINDER_TTS_OPS_HIP */
