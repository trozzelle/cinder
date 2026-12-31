/*
 * Cinder: kernels/hip/models/head_screen_gather_ops.hip
 *
 * HeadScreen candidate visitor, compact top-K gather, and 2b drafter kernels.
 */
#ifndef CINDER_HIP_HEAD_SCREEN_GATHER_OPS_HIP
#define CINDER_HIP_HEAD_SCREEN_GATHER_OPS_HIP

#include "hip/core/hip_common.hip"

template <typename Visitor>
__device__ __forceinline__ void hs_visit_candidates(
	const float    *m_logits,
	const float    *m_hot,
	const uint32_t *m_hot_ids,
	uint32_t        n_hot_blocks,
	const uint8_t  *m_surv_flags,
	uint32_t        V,
	uint32_t        B,
	uint32_t       *sh_act_b,
	uint32_t       *sh_act_cnt,
	Visitor         visit)
{
	const uint32_t tid        = threadIdx.x;
	const uint32_t n_hot_elem = n_hot_blocks * 128u;
	for (uint32_t idx = tid; idx < n_hot_elem; idx += 256u) {
		const uint32_t tok = m_hot_ids[idx >> 7] * 128u + (idx & 127u);
		if (tok < V)
			visit(tok, m_hot[idx]);
	}

	for (uint32_t b0 = 0u; b0 < B; b0 += 128u) {
		if (tid == 0u)
			*sh_act_cnt = 0u;
		__syncthreads();

		if (tid < 128u) {
			const uint32_t b = b0 + tid;
			if (b < B && m_surv_flags[b] != 0u) {
				const uint32_t slot = lds_atomic_add_u32(sh_act_cnt, 1u);
				sh_act_b[slot]      = b;
			}
		}
		__syncthreads();

		const uint32_t act = *sh_act_cnt;
		for (uint32_t p = (tid >> 7); p < act; p += 2u) {
			const uint32_t tok = (sh_act_b[p] << 7) + (tid & 127u);
			if (tok < V)
				visit(tok, m_logits[tok]);
		}
		__syncthreads();
	}
}

extern "C" __global__ __launch_bounds__(256) void head_screen_gather_topk(
	const float    *logits_full,
	const float    *hot_logits,
	const uint32_t *hot_block_ids,
	const uint32_t *hot_counts,
	const uint8_t  *surv_flags,
	uint32_t       *out_rows_u32,
	uint32_t        V,
	uint32_t        B,
	uint32_t        H,
	uint32_t        top_k)
{
	const uint32_t m       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = 8u;

	/* Matches CompactLogitRow: count (1 u32) + ids[256] (256 u32) + logits[256] (256 u32). */
	constexpr uint32_t kRowStrideU32 = 1u + 256u + 256u;
	uint32_t          *dst_u32       = out_rows_u32 + static_cast<uint64_t>(m) * kRowStrideU32;
	int32_t           *dst_ids       = reinterpret_cast<int32_t *>(dst_u32 + 1u);
	float             *dst_logits    = reinterpret_cast<float *>(dst_u32 + 1u + 256u);

	const float    *m_logits     = logits_full + static_cast<uint64_t>(m) * static_cast<uint64_t>(V);
	const float    *m_hot        = hot_logits + static_cast<uint64_t>(m) * static_cast<uint64_t>(H) * 128ull;
	const uint32_t *m_hot_ids    = hot_block_ids + static_cast<uint64_t>(m) * static_cast<uint64_t>(H);
	const uint32_t  n_hot_blocks = hot_counts[m];
	const uint8_t  *m_surv_flags = surv_flags + static_cast<uint64_t>(m) * static_cast<uint64_t>(B);

	__shared__ uint32_t sh_act_b[128];
	__shared__ uint32_t sh_act_cnt;
	__shared__ float    sh_wmax[8];
	__shared__ uint32_t sh_widx[8];
	__shared__ uint32_t sh_u32[8];
	__shared__ int32_t  sh_ids[256];
	__shared__ float    sh_vals[256];
	__shared__ uint32_t sh_cnt;

	if (top_k <= 1u) {
		float    best_v = -INFINITY;
		uint32_t best_t = 0xFFFFFFFFu;
		hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
				    V, B, sh_act_b, &sh_act_cnt,
				    [&](uint32_t tok, float v) {
					    if (v == v && (v > best_v || (v == best_v && tok < best_t))) {
						    best_v = v;
						    best_t = tok;
					    }
				    });
		wave32_argmax_lowidx(best_v, best_t);
		if (lane == 0u) {
			sh_wmax[warp] = best_v;
			sh_widx[warp] = best_t;
		}
		__syncthreads();
		if (warp == 0u) {
			float    gv = (lane < n_warps) ? sh_wmax[lane] : -INFINITY;
			uint32_t gt = (lane < n_warps) ? sh_widx[lane] : 0xFFFFFFFFu;
			wave32_argmax_lowidx(gv, gt);
			if (lane == 0u) {
				sh_vals[0] = (gt < V) ? gv : -INFINITY;
				sh_ids[0]  = (gt < V) ? static_cast<int32_t>(gt) : -1;
				sh_cnt     = (gt < V) ? 1u : 0u;
			}
		}
		__syncthreads();
		const uint32_t keep = sh_cnt;
		if (tid == 0u)
			dst_u32[0] = keep;
		dst_ids[tid]    = (tid < keep) ? sh_ids[tid] : -1;
		dst_logits[tid] = (tid < keep) ? sh_vals[tid] : -INFINITY;
		return;
	}

	const uint32_t want_k = (top_k < 256u) ? top_k : 256u;
	uint32_t local_valid = 0u;
	hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
			    V, B, sh_act_b, &sh_act_cnt,
			    [&](uint32_t /*tok*/, float v) {
				    if (v == v)
					    local_valid++;
			    });
	uint32_t wv = wave32_sum(local_valid);
	if (lane == 0u)
		sh_u32[warp] = wv;
	__syncthreads();
	if (warp == 0u) {
		uint32_t tv = wave32_sum((lane < n_warps) ? sh_u32[lane] : 0u);
		if (lane == 0u)
			sh_cnt = tv;
	}
	__syncthreads();
	const uint32_t total_valid = sh_cnt;
	const uint32_t keep        = (want_k < total_valid) ? want_k : total_valid;

	if (keep == 0u) {
		if (tid == 0u)
			dst_u32[0] = 0u;
		dst_ids[tid]    = -1;
		dst_logits[tid] = -INFINITY;
		return;
	}

	uint32_t cur = 0u;
	for (int bit = 31; bit >= 0; --bit) {
		const uint32_t cand = cur | (1u << static_cast<uint32_t>(bit));
		uint32_t       c    = 0u;
		hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
				    V, B, sh_act_b, &sh_act_cnt,
				    [&](uint32_t /*tok*/, float v) {
					    if (v == v && hs_f32_to_ordered_u32(v) >= cand)
						    c++;
				    });
		uint32_t wc = wave32_sum(c);
		if (lane == 0u)
			sh_u32[warp] = wc;
		__syncthreads();
		if (warp == 0u) {
			uint32_t tc = wave32_sum((lane < n_warps) ? sh_u32[lane] : 0u);
			if (lane == 0u)
				sh_cnt = tc;
		}
		__syncthreads();
		if (sh_cnt >= keep)
			cur = cand;
	}
	const float kth_val = hs_ordered_u32_to_f32(cur);

	uint32_t l_gt = 0u;
	uint32_t l_eq = 0u;
	hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
			    V, B, sh_act_b, &sh_act_cnt,
			    [&](uint32_t /*tok*/, float v) {
				    /* Branchless: the if/else-if form is merged into a select between &l_gt and &l_eq, which spills both to scratch. */
				    l_gt += static_cast<uint32_t>(v > kth_val);
				    l_eq += static_cast<uint32_t>(v == kth_val);
			    });
	{
		uint32_t wg = wave32_sum(l_gt);
		uint32_t we = wave32_sum(l_eq);
		if (lane == 0u) {
			sh_widx[warp] = wg;
			sh_u32[warp]  = we;
		}
		__syncthreads();
		if (warp == 0u) {
			uint32_t tg = wave32_sum((lane < n_warps) ? sh_widx[lane] : 0u);
			uint32_t te = wave32_sum((lane < n_warps) ? sh_u32[lane] : 0u);
			if (lane == 0u) {
				sh_widx[0] = tg;
				sh_u32[0]  = te;
			}
		}
		__syncthreads();
	}
	const uint32_t gt_total = sh_widx[0];
	const uint32_t eq_total = sh_u32[0];
	const uint32_t eq_quota = (keep > gt_total) ? (keep - gt_total) : 0u;

	uint32_t eq_max_id = V;
	if (eq_total > eq_quota) {
		uint32_t lo = 0u;
		uint32_t hi = V;
		for (uint32_t step = 0u; step < 24u && lo < hi; step++) {
			const uint32_t mid = lo + ((hi - lo) >> 1);
			uint32_t c_le = 0u;
			hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
					    V, B, sh_act_b, &sh_act_cnt,
					    [&](uint32_t tok, float v) {
						    if (v == v && v == kth_val && tok <= mid)
							    c_le++;
					    });
			uint32_t wc = wave32_sum(c_le);
			if (lane == 0u)
				sh_u32[warp] = wc;
			__syncthreads();
			if (warp == 0u) {
				uint32_t tc = wave32_sum((lane < n_warps) ? sh_u32[lane] : 0u);
				if (lane == 0u)
					sh_cnt = tc;
			}
			__syncthreads();
			if (sh_cnt >= eq_quota)
				hi = mid;
			else
				lo = mid + 1u;
		}
		eq_max_id = lo;
	}

	sh_ids[tid]  = 0x7FFFFFFF;
	sh_vals[tid] = -INFINITY;
	if (tid == 0u)
		sh_cnt = 0u;
	__syncthreads();

	hs_visit_candidates(m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
			    V, B, sh_act_b, &sh_act_cnt,
			    [&](uint32_t tok, float v) {
				    if (v == v && (v > kth_val ||
						   (v == kth_val && eq_quota > 0u && tok <= eq_max_id))) {
					    const uint32_t pos = lds_atomic_add_u32(&sh_cnt, 1u);
					    if (pos < 256u) {
						    sh_ids[pos]  = static_cast<int32_t>(tok);
						    sh_vals[pos] = v;
					    }
				    }
			    });
	__syncthreads();

	for (uint32_t k = 2u; k <= 256u; k <<= 1) {
		for (uint32_t j = (k >> 1); j > 0u; j >>= 1) {
			const uint32_t ixj = tid ^ j;
			if (ixj > tid) {
				const float   va = sh_vals[tid];
				const int32_t ia = sh_ids[tid];
				const float   vb = sh_vals[ixj];
				const int32_t ib = sh_ids[ixj];
				const bool a_better = (va > vb) ||
						      (va == vb &&
						       static_cast<uint32_t>(ia) < static_cast<uint32_t>(ib));
				const bool want_a_first = ((tid & k) == 0u);
				if (want_a_first ? !a_better : a_better) {
					sh_vals[tid] = vb;
					sh_ids[tid]  = ib;
					sh_vals[ixj] = va;
					sh_ids[ixj]  = ia;
				}
			}
			__syncthreads();
		}
	}

	if (tid == 0u)
		dst_u32[0] = keep;
	dst_ids[tid]    = (tid < keep) ? sh_ids[tid] : -1;
	dst_logits[tid] = (tid < keep) ? sh_vals[tid] : -INFINITY;
}

extern "C" __global__ __launch_bounds__(128) void head_screen_draft_2b(
	const float    *X,
	const uint32_t *codes2,
	const uint16_t *scales2,
	float          *logits_out,
	uint32_t        V,
	uint32_t        K)
{
	const uint32_t b        = blockIdx.x;
	const uint32_t m        = blockIdx.y;
	const uint32_t tid      = threadIdx.x;
	const uint32_t j        = (b << 7) + tid;
	const bool     active   = (j < V);
	const uint32_t n_groups = K >> 7;
	const float   *xm       = X + static_cast<uint64_t>(m) * static_cast<uint64_t>(K);

	__shared__ float sh_x[128];
	float            acc2 = 0.0f;

	for (uint32_t g = 0u; g < n_groups; g++) {
		sh_x[tid] = xm[static_cast<uint64_t>(g) * 128ull + tid];
		__syncthreads();

		if (active) {
			const uint64_t V64 = static_cast<uint64_t>(V);
			const uint64_t g64 = static_cast<uint64_t>(g);
			const float    s2  = f16_bits_to_f32(scales2[g64 * V64 + j]);
			const uint64_t c2b = g64 * 8ull;
			float          g2  = 0.0f;
			for (uint32_t u = 0u; u < 8u; u++) {
				const uint32_t w2 = codes2[(c2b + u) * V64 + j];
				const uint32_t kb = u << 4;
#pragma unroll
				for (uint32_t n = 0u; n < 16u; n++) {
					const float q = static_cast<float>((w2 >> (n * 2u)) & 0x3u) - 1.5f;
					g2            = fmaf(sh_x[kb + n], q, g2);
				}
			}
			acc2 = fmaf(s2, g2, acc2);
		}
		__syncthreads();
	}

	if (active)
		logits_out[static_cast<uint64_t>(m) * static_cast<uint64_t>(V) + j] = acc2;
}

#endif /* CINDER_HIP_HEAD_SCREEN_GATHER_OPS_HIP */
