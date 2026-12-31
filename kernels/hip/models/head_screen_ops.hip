/*
 * Cinder: kernels/hip/models/head_screen_ops.hip
 *
 * HeadScreen 2-stage exact LM head pruning and 2b candidate refinement kernels.
 */
#ifndef CINDER_HIP_HEAD_SCREEN_OPS_HIP
#define CINDER_HIP_HEAD_SCREEN_OPS_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* HeadScreen: 2-stage exact LM head pruning + compact top-k + 2b drafter     */
/*   All reductions use Wave32 shuffles and LDS (ZERO PCIe / global atomics). */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ uint32_t hs_f32_to_ordered_u32(float f)
{
	const uint32_t u    = __float_as_uint(f);
	const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
	return u ^ mask;
}

__device__ __forceinline__ float hs_ordered_u32_to_f32(uint32_t u)
{
	const uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
	return __uint_as_float(u ^ mask);
}

__device__ __forceinline__ void hs_eval_4b_xnorm(const float    *xm,
						 const uint32_t *codes4,
						 const uint16_t *scales4,
						 uint32_t        V,
						 uint32_t        n_groups,
						 uint32_t        j,
						 bool            active,
						 float          *sh_x,
						 float          *sh_red,
						 float          &out_hat4,
						 float          &out_xnorm)
{
	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	float acc4     = 0.0f;
	float xnorm_sq = 0.0f;

	for (uint32_t g = 0u; g < n_groups; g++) {
		const float xv = xm[static_cast<uint64_t>(g) * 128ull + tid];
		sh_x[tid]      = xv;
		xnorm_sq       = fmaf(xv, xv, xnorm_sq);
		__syncthreads();

		if (active) {
			const float sc = f16_bits_to_f32(
				scales4[static_cast<uint64_t>(g) * static_cast<uint64_t>(V) + j]);
			const uint64_t cbase = static_cast<uint64_t>(g) * 16ull;
			float g_acc = 0.0f;
			for (uint32_t u = 0u; u < 16u; u++) {
				const uint32_t word = codes4[(cbase + u) * static_cast<uint64_t>(V) + j];
				const uint32_t kb   = u << 3;
#pragma unroll
				for (uint32_t n = 0u; n < 8u; n++) {
					const float q = static_cast<float>((word >> (n * 4u)) & 0xFu) - 7.5f;
					g_acc         = fmaf(sh_x[kb + n], q, g_acc);
				}
			}
			acc4 = fmaf(sc, g_acc, acc4);
		}
		__syncthreads();
	}

	float xn_w = wave32_sum(xnorm_sq);
	if (lane == 0u)
		sh_red[warp] = xn_w;
	__syncthreads();
	if (warp == 0u) {
		float tot = wave32_sum((lane < 4u) ? sh_red[lane] : 0.0f);
		if (lane == 0u)
			sh_red[4] = sqrtf(tot);
	}
	__syncthreads();
	out_hat4  = acc4;
	out_xnorm = sh_red[4];
}

extern "C" __global__ __launch_bounds__(128) void head_screen_4b(
	const float    *X,
	const uint32_t *codes4,
	const uint16_t *scales4,
	const float    *enorm4,
	float          *bmax,
	float          *bub4,
	uint32_t        V,
	uint32_t        K)
{
	const uint32_t b        = blockIdx.x;
	const uint32_t m        = blockIdx.y;
	const uint32_t tid      = threadIdx.x;
	const uint32_t warp     = tid >> 5;
	const uint32_t lane     = tid & 31u;
	const uint32_t j        = (b << 7) + tid;
	const bool     active   = (j < V);
	const uint32_t n_groups = K >> 7;
	const float   *xm       = X + static_cast<uint64_t>(m) * static_cast<uint64_t>(K);

	__shared__ float sh_x[128];
	__shared__ float sh_red[8];

	float yhat4 = 0.0f;
	float xnorm = 0.0f;
	hs_eval_4b_xnorm(xm, codes4, scales4, V, n_groups, j, active, sh_x, sh_red, yhat4, xnorm);

	float my_hat = -INFINITY;
	float my_ub  = -INFINITY;
	if (active) {
		my_hat = yhat4;
		my_ub  = yhat4 + ((xnorm > 0.0f) ? xnorm * enorm4[j] : 0.0f) + 1e-5f;
	}

	const float wm = wave32_max(my_hat);
	const float wu = wave32_max(my_ub);
	if (lane == 0u) {
		sh_red[warp]      = wm;
		sh_red[4u + warp] = wu;
	}
	__syncthreads();
	if (warp == 0u) {
		const float gm = wave32_max((lane < 4u) ? sh_red[lane] : -INFINITY);
		const float gu = wave32_max((lane < 4u) ? sh_red[4u + lane] : -INFINITY);
		if (lane == 0u) {
			const uint64_t idx = static_cast<uint64_t>(m) * static_cast<uint64_t>(gridDim.x) + b;
			bmax[idx]          = gm;
			bub4[idx]          = gu;
		}
	}
}

extern "C" __global__ __launch_bounds__(256) void head_screen_mark_topk(
	const float *bmax,
	uint8_t     *hot_flags,
	uint32_t    *hot_block_ids,
	uint32_t    *hot_counts,
	uint32_t     B,
	uint32_t     H)
{
	const uint32_t m       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	uint8_t       *m_flags = hot_flags + static_cast<uint64_t>(m) * static_cast<uint64_t>(B);
	const float   *m_bmax  = bmax + static_cast<uint64_t>(m) * static_cast<uint64_t>(B);
	uint32_t      *m_ids   = hot_block_ids + static_cast<uint64_t>(m) * static_cast<uint64_t>(H);

	for (uint32_t b = tid; b < B; b += blockDim.x)
		m_flags[b] = 0u;
	__syncthreads();

	__shared__ float    sh_v[8];
	__shared__ uint32_t sh_i[8];
	__shared__ uint32_t sh_sel;

	const uint32_t keep        = (H < B) ? H : B;
	uint32_t       valid_count = 0u;
	for (uint32_t iter = 0u; iter < keep; iter++) {
		float    best_v = -INFINITY;
		uint32_t best_b = 0xFFFFFFFFu;
		for (uint32_t b = tid; b < B; b += blockDim.x) {
			if (m_flags[b] == 0u) {
				const float v = m_bmax[b];
				if (v > best_v || (v == best_v && b < best_b)) {
					best_v = v;
					best_b = b;
				}
			}
		}
		wave32_argmax_lowidx(best_v, best_b);
		if (lane == 0u) {
			sh_v[warp] = best_v;
			sh_i[warp] = best_b;
		}
		__syncthreads();

		if (warp == 0u) {
			float    gv = (lane < n_warps) ? sh_v[lane] : -INFINITY;
			uint32_t gi = (lane < n_warps) ? sh_i[lane] : 0xFFFFFFFFu;
			wave32_argmax_lowidx(gv, gi);
			if (lane == 0u) {
				sh_sel = gi;
				if (gi < B) {
					m_flags[gi] = 1u;
					m_ids[iter] = gi;
				}
			}
		}
		__syncthreads();
		/* Every remaining block score is NaN: nothing further is selectable. */
		if (sh_sel >= B)
			break;
		valid_count++;
	}

	if (tid == 0u)
		hot_counts[m] = valid_count;
}

extern "C" __global__ __launch_bounds__(128) void head_screen_refine_2b(
	const float    *X,
	const uint32_t *codes4,
	const uint16_t *scales4,
	const uint32_t *codes2,
	const uint16_t *scales2,
	const float    *enorm6,
	const float    *bub4,
	const uint8_t  *hot_flags,
	const float    *hot_logits,
	const uint32_t *hot_counts,
	uint8_t        *surv_flags,
	uint32_t        V,
	uint32_t        K,
	uint32_t        B,
	uint32_t        H,
	uint32_t        top_k)
{
	const uint32_t b     = blockIdx.x;
	const uint32_t m     = blockIdx.y;
	const uint32_t tid   = threadIdx.x;
	const uint32_t warp  = tid >> 5;
	const uint32_t lane  = tid & 31u;
	const uint64_t b_idx = static_cast<uint64_t>(m) * static_cast<uint64_t>(B) + b;

	if (b >= B)
		return;
	if (hot_flags[b_idx] != 0u) {
		if (tid == 0u)
			surv_flags[b_idx] = 0u;
		return;
	}

	__shared__ float    sh_x[128];
	__shared__ float    sh_red[8];
	__shared__ uint32_t sh_cnt[4];
	__shared__ float    sh_kth;

	const uint32_t n_hot     = hot_counts[m] * 128u;
	const float   *m_hot     = hot_logits + static_cast<uint64_t>(m) * static_cast<uint64_t>(H) * 128ull;

	if (top_k <= 1u) {
		float mx = -INFINITY;
		for (uint32_t i = tid; i < n_hot; i += 128u) {
			const float v = m_hot[i];
			if (v == v && v > mx)
				mx = v;
		}
		const float wm = wave32_max(mx);
		if (lane == 0u)
			sh_red[warp] = wm;
		__syncthreads();
		if (warp == 0u) {
			const float gm = wave32_max((lane < 4u) ? sh_red[lane] : -INFINITY);
			if (lane == 0u)
				sh_kth = gm;
		}
		__syncthreads();
	} else {
		uint32_t local_valid = 0u;
		for (uint32_t i = tid; i < n_hot; i += 128u) {
			const float v = m_hot[i];
			if (v == v && v > -INFINITY)
				local_valid++;
		}
		uint32_t wv = wave32_sum(local_valid);
		if (lane == 0u)
			sh_cnt[warp] = wv;
		__syncthreads();
		if (warp == 0u) {
			uint32_t tv = wave32_sum((lane < 4u) ? sh_cnt[lane] : 0u);
			if (lane == 0u)
				sh_cnt[0] = tv;
		}
		__syncthreads();
		const uint32_t total_valid = sh_cnt[0];

		if (total_valid < top_k) {
			if (tid == 0u)
				sh_kth = -INFINITY;
			__syncthreads();
		} else {
			uint32_t cur = 0u;
			for (int bit = 31; bit >= 0; --bit) {
				const uint32_t cand = cur | (1u << static_cast<uint32_t>(bit));
				uint32_t c = 0u;
				for (uint32_t i = tid; i < n_hot; i += 128u) {
					const float v = m_hot[i];
					if (v == v && v > -INFINITY && hs_f32_to_ordered_u32(v) >= cand)
						c++;
				}
				uint32_t wc = wave32_sum(c);
				if (lane == 0u)
					sh_cnt[warp] = wc;
				__syncthreads();
				if (warp == 0u) {
					uint32_t tc = wave32_sum((lane < 4u) ? sh_cnt[lane] : 0u);
					if (lane == 0u)
						sh_cnt[0] = tc;
				}
				__syncthreads();
				if (sh_cnt[0] >= top_k)
					cur = cand;
			}
			if (tid == 0u)
				sh_kth = hs_ordered_u32_to_f32(cur);
			__syncthreads();
		}
	}

	const float kth_best = sh_kth;
	if (bub4[b_idx] < kth_best) {
		if (tid == 0u)
			surv_flags[b_idx] = 0u;
		return;
	}

	const uint32_t j        = (b << 7) + tid;
	const bool     active   = (j < V);
	const uint32_t n_groups = K >> 7;
	const float   *xm       = X + static_cast<uint64_t>(m) * static_cast<uint64_t>(K);
	float          acc6     = 0.0f;
	float          xnorm_sq = 0.0f;

	for (uint32_t g = 0u; g < n_groups; g++) {
		const float xv = xm[static_cast<uint64_t>(g) * 128ull + tid];
		sh_x[tid]      = xv;
		xnorm_sq       = fmaf(xv, xv, xnorm_sq);
		__syncthreads();

		if (active) {
			const uint64_t V64 = static_cast<uint64_t>(V);
			const uint64_t g64 = static_cast<uint64_t>(g);
			const float    s4  = f16_bits_to_f32(scales4[g64 * V64 + j]);
			const float    s2  = f16_bits_to_f32(scales2[g64 * V64 + j]);
			const uint64_t c4b = g64 * 16ull;
			const uint64_t c2b = g64 * 8ull;
			float          g4  = 0.0f;
			float          g2  = 0.0f;

			for (uint32_t u = 0u; u < 16u; u++) {
				const uint32_t w4 = codes4[(c4b + u) * V64 + j];
				const uint32_t kb = u << 3;
#pragma unroll
				for (uint32_t n = 0u; n < 8u; n++) {
					const float q = static_cast<float>((w4 >> (n * 4u)) & 0xFu) - 7.5f;
					g4            = fmaf(sh_x[kb + n], q, g4);
				}
			}
			for (uint32_t u = 0u; u < 8u; u++) {
				const uint32_t w2 = codes2[(c2b + u) * V64 + j];
				const uint32_t kb = u << 4;
#pragma unroll
				for (uint32_t n = 0u; n < 16u; n++) {
					const float q = static_cast<float>((w2 >> (n * 2u)) & 0x3u) - 1.5f;
					g2            = fmaf(sh_x[kb + n], q, g2);
				}
			}
			acc6 = fmaf(s4, g4, fmaf(s2, g2, acc6));
		}
		__syncthreads();
	}

	float xn_w = wave32_sum(xnorm_sq);
	if (lane == 0u)
		sh_red[warp] = xn_w;
	__syncthreads();
	if (warp == 0u) {
		float tot = wave32_sum((lane < 4u) ? sh_red[lane] : 0.0f);
		if (lane == 0u)
			sh_red[4] = sqrtf(tot);
	}
	__syncthreads();
	const float xnorm = sh_red[4];

	float my_ub = -INFINITY;
	if (active)
		my_ub = acc6 + ((xnorm > 0.0f) ? xnorm * enorm6[j] : 0.0f) + 1e-5f;

	const float wu = wave32_max(my_ub);
	if (lane == 0u)
		sh_red[warp] = wu;
	__syncthreads();
	if (warp == 0u) {
		const float gu = wave32_max((lane < 4u) ? sh_red[lane] : -INFINITY);
		if (lane == 0u)
			surv_flags[b_idx] = (gu >= kth_best) ? 1u : 0u;
	}
}

#endif /* CINDER_HIP_HEAD_SCREEN_OPS_HIP */
