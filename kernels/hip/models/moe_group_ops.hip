/*
 * Cinder: kernels/hip/models/moe_group_ops.hip
 *
 * Token-grouped MoE prefill prep, scatter/gather, and reduction kernels for HIP/CUDA.
 */
#ifndef CINDER_HIP_MOE_GROUP_OPS_HIP
#define CINDER_HIP_MOE_GROUP_OPS_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 10b. Token-grouped MoE prefill (format-agnostic, zero-sync, atomic-free)   */
/* -------------------------------------------------------------------------- */

/*
 * Prefill groups the (token, top-k slot) routing pairs by local expert so the
 * per-format grouped GEMM kernels (quant_<fmt>.hip) run one 64-row matrix-core
 * tile per (expert, 64 rows) instead of one GEMV per slot. Everything stays in
 * VRAM on one stream: tile_count[0] is produced on device and the grouped GEMM
 * kernels launch with grid.y = moe_max_group_tiles(...) and exit when
 * blockIdx.y >= tile_count[0], so there is no host readback. All atomics are
 * workgroup-scope LDS atomics (ds_add); there are no global or PCIe atomics.
 */

static constexpr uint32_t MOE_GROUP_MAX_LOCAL    = 512u;
static constexpr uint32_t MOE_GROUP_THREADS      = 256u;
static constexpr uint32_t MOE_INVALID_SORTED_IDX = 0xFFFFFFFFu;

/* Workgroup-scope LDS atomic add returning the previous value. */
__device__ __forceinline__ uint32_t lds_atomic_add_u32(uint32_t *lds_addr, uint32_t v)
{
#ifdef __CUDACC__
	return atomicAdd_block(lds_addr, v);
#else
	return __hip_atomic_fetch_add(lds_addr, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#endif
}

/*
 * moe_group_tokens: counting-sort the n_tokens * top_k routing pairs by local expert.
 *   Grid: (1, 1, 1), Block: (256, 1, 1); supports n_local = exp_end - exp_start <= 512.
 *   Outputs (all VRAM):
 *     expert_offsets[0 .. n_local]      exclusive prefix sum of per-expert counts
 *     sorted_tok_idx[0 .. total)        source token of each sorted row
 *     tok_slot_to_sorted[0 .. T)        sorted row of each (token, slot) or MOE_INVALID_SORTED_IDX
 *     tile_map[0 .. tile_count[0])      one HipMoeTile per (expert, 64-row chunk), expert order
 *     tile_count[0]                     number of tiles
 *   Rows of one expert are contiguous; their order inside an expert is unspecified (LDS
 *   cursor scatter) and never affects results: every GEMM output row depends only on its own
 *   input row, and moe_ungroup_weighted_reduce accumulates slots in fixed k order.
 */
extern "C" __global__ __launch_bounds__(256) void moe_group_tokens(const int32_t *expert_ids,
								   uint32_t      *expert_offsets,
								   uint32_t      *sorted_tok_idx,
								   uint32_t      *tok_slot_to_sorted,
								   HipMoeTile    *tile_map,
								   uint32_t      *tile_count,
								   uint32_t       n_tokens,
								   uint32_t       top_k,
								   uint32_t       exp_start,
								   uint32_t       exp_end)
{
	__shared__ uint32_t sh_count[MOE_GROUP_MAX_LOCAL];
	__shared__ uint32_t sh_cursor[MOE_GROUP_MAX_LOCAL];
	__shared__ uint32_t sh_toff[MOE_GROUP_MAX_LOCAL];
	__shared__ uint32_t sh_scan_c[MOE_GROUP_THREADS];
	__shared__ uint32_t sh_scan_t[MOE_GROUP_THREADS];

	const uint32_t tid     = threadIdx.x;
	const uint32_t n_local = (exp_end > exp_start) ? (exp_end - exp_start) : 0u;
	const uint32_t n_slots = n_tokens * top_k;

	if (n_local == 0u || n_local > MOE_GROUP_MAX_LOCAL) {
		if (tid == 0u) {
			tile_count[0] = 0u;
			if (n_local == 0u)
				expert_offsets[0] = 0u;
		}
		return;
	}

	/* 1. Per-expert histogram (LDS atomics). */
	for (uint32_t e = tid; e < n_local; e += MOE_GROUP_THREADS)
		sh_count[e] = 0u;
	__syncthreads();

	for (uint32_t s = tid; s < n_slots; s += MOE_GROUP_THREADS) {
		const int32_t eid = expert_ids[s];
		if (eid >= static_cast<int32_t>(exp_start) && eid < static_cast<int32_t>(exp_end))
			(void)lds_atomic_add_u32(&sh_count[static_cast<uint32_t>(eid) - exp_start], 1u);
	}
	__syncthreads();

	/* 2. Exclusive prefix sums of row counts and tile counts (2 experts per thread). */
	const uint32_t e0     = 2u * tid;
	const uint32_t e1     = e0 + 1u;
	const uint32_t c0     = (e0 < n_local) ? sh_count[e0] : 0u;
	const uint32_t c1     = (e1 < n_local) ? sh_count[e1] : 0u;
	const uint32_t t0     = (c0 + WMMA_BM - 1u) / WMMA_BM;
	const uint32_t t1     = (c1 + WMMA_BM - 1u) / WMMA_BM;
	const uint32_t psum_c = c0 + c1;
	const uint32_t psum_t = t0 + t1;
	sh_scan_c[tid]        = psum_c;
	sh_scan_t[tid]        = psum_t;
	for (uint32_t off = 1u; off < MOE_GROUP_THREADS; off <<= 1) {
		__syncthreads();
		const uint32_t vc = (tid >= off) ? sh_scan_c[tid - off] : 0u;
		const uint32_t vt = (tid >= off) ? sh_scan_t[tid - off] : 0u;
		__syncthreads();
		sh_scan_c[tid] += vc;
		sh_scan_t[tid] += vt;
	}
	__syncthreads();

	const uint32_t excl_c = sh_scan_c[tid] - psum_c;
	const uint32_t excl_t = sh_scan_t[tid] - psum_t;
	if (e0 < n_local) {
		expert_offsets[e0] = excl_c;
		sh_cursor[e0]      = excl_c;
		sh_toff[e0]        = excl_t;
	}
	if (e1 < n_local) {
		expert_offsets[e1] = excl_c + c0;
		sh_cursor[e1]      = excl_c + c0;
		sh_toff[e1]        = excl_t + t0;
	}
	if (tid == MOE_GROUP_THREADS - 1u) {
		expert_offsets[n_local] = sh_scan_c[tid];
		tile_count[0]           = sh_scan_t[tid];
	}
	__syncthreads();

	/* 3. Scatter (token, slot) pairs to their expert's rows via LDS cursors. */
	for (uint32_t s = tid; s < n_slots; s += MOE_GROUP_THREADS) {
		const int32_t eid = expert_ids[s];
		if (eid >= static_cast<int32_t>(exp_start) && eid < static_cast<int32_t>(exp_end)) {
			const uint32_t pos = lds_atomic_add_u32(&sh_cursor[static_cast<uint32_t>(eid) - exp_start], 1u);
			sorted_tok_idx[pos]   = s / top_k;
			tok_slot_to_sorted[s] = pos;
		} else {
			tok_slot_to_sorted[s] = MOE_INVALID_SORTED_IDX;
		}
	}
	__syncthreads();

	/* 4. Emit one tile per 64-row chunk of every non-empty expert (cursor == offset + count now). */
	for (uint32_t e = tid; e < n_local; e += MOE_GROUP_THREADS) {
		const uint32_t cnt    = sh_count[e];
		const uint32_t base   = sh_cursor[e] - cnt;
		const uint32_t n_t    = (cnt + WMMA_BM - 1u) / WMMA_BM;
		const uint32_t t_base = sh_toff[e];
		for (uint32_t j = 0u; j < n_t; j++) {
			const uint32_t rem = cnt - j * WMMA_BM;
			HipMoeTile     t;
			t.local_exp       = e;
			t.m_start         = base + j * WMMA_BM;
			t.m_len           = (rem < WMMA_BM) ? rem : WMMA_BM;
			t.pad             = 0u;
			tile_map[t_base + j] = t;
		}
	}
}

/*
 * moe_gather_sorted_x: sorted_x[s, :] = x[sorted_tok_idx[s], :] for s < expert_offsets[n_local].
 *   Grid: (n_tokens * top_k, 1, 1), Block: (256, 1, 1); surplus blocks exit on device.
 */
extern "C" __global__ __launch_bounds__(256) void moe_gather_sorted_x(const float    *x,
								      const uint32_t *sorted_tok_idx,
								      const uint32_t *expert_offsets,
								      float          *sorted_x,
								      uint32_t        n_local,
								      uint32_t        d_model)
{
	const uint32_t s = blockIdx.x;
	if (s >= expert_offsets[n_local])
		return;

	const float *src = x + static_cast<uint64_t>(sorted_tok_idx[s]) * static_cast<uint64_t>(d_model);
	float       *dst = sorted_x + static_cast<uint64_t>(s) * static_cast<uint64_t>(d_model);
	if ((d_model & 3u) == 0u) {
		const uint32_t n4 = d_model >> 2;
		for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x)
			reinterpret_cast<float4 *>(dst)[i] = reinterpret_cast<const float4 *>(src)[i];
	} else {
		for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x)
			dst[i] = src[i];
	}
}

/*
 * moe_ungroup_weighted_reduce: out[t, col] = sum_{k = 0 .. top_k - 1} w[t, k] * sorted_out[row(t, k), col]
 * over slots whose expert is local (tok_slot_to_sorted != MOE_INVALID_SORTED_IDX), in fixed ascending
 * k order. Deterministic, atomic-free; tokens without local slots write zeros.
 *   Grid: (ceil(d_model / 256), n_tokens, 1), Block: (256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void moe_ungroup_weighted_reduce(const float    *sorted_out,
									      const uint32_t *tok_slot_to_sorted,
									      const float    *expert_weights,
									      float          *out,
									      uint32_t        n_tokens,
									      uint32_t        d_model,
									      uint32_t        top_k)
{
	const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t t   = blockIdx.y;
	if (col >= d_model || t >= n_tokens)
		return;

	float acc = 0.0f;
	for (uint32_t k = 0u; k < top_k; k++) {
		const uint64_t tk = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k) + static_cast<uint64_t>(k);
		const uint32_t s  = tok_slot_to_sorted[tk];
		if (s == MOE_INVALID_SORTED_IDX)
			continue;
		acc = fmaf(sorted_out[static_cast<uint64_t>(s) * static_cast<uint64_t>(d_model) + col],
			   expert_weights[tk], acc);
	}
	out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + col] = acc;
}

/*
 * moe_scatter_sorted_weights: sorted_weights[tok_slot_to_sorted[s]] = expert_weights[s].
 * Grid: (ceil(n_slots / 256), 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void moe_scatter_sorted_weights(
	const uint32_t *tok_slot_to_sorted,
	const float    *expert_weights,
	float          *sorted_weights,
	uint32_t        n_slots)
{
	const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
	if (s >= n_slots)
		return;
	const uint32_t pos = tok_slot_to_sorted[s];
	if (pos != MOE_INVALID_SORTED_IDX)
		sorted_weights[pos] = expert_weights[s];
}

/*
 * moe_scale_x_slots: scaled_x[s, i] = x[s / top_k, i] * weights[s] for s < n_tokens * top_k.
 *   Grid: (ceil(n_tokens * top_k * d_model / 256), 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void moe_scale_x_slots(const float *x,
								     const float *weights,
								     float       *scaled_x,
								     uint32_t     n_tokens,
								     uint32_t     d_model,
								     uint32_t     top_k)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k) *
			       static_cast<uint64_t>(d_model);
	if (gid >= total)
		return;
	const uint64_t s = gid / d_model;
	const uint32_t i = static_cast<uint32_t>(gid - s * d_model);
	const uint64_t t = s / top_k;
	scaled_x[gid] = x[t * d_model + i] * weights[s];
}

/*
 * moe_sum_slots: out[t, i] = sum_{k = 0 .. top_k - 1} slot_out[(t * top_k + k) * d_model + i].
 *   Grid: (ceil(n_tokens * d_model / 256), 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void moe_sum_slots(const float *slot_out,
								 float       *out,
								 uint32_t     n_tokens,
								 uint32_t     d_model,
								 uint32_t     top_k)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(d_model);
	if (gid >= total)
		return;
	const uint64_t t = gid / d_model;
	const uint32_t i = static_cast<uint32_t>(gid - t * d_model);
	float acc = 0.0f;
	for (uint32_t k = 0u; k < top_k; k++)
		acc += slot_out[(t * top_k + k) * d_model + i];
	out[gid] = acc;
}

/*
 * moe_scale_rows: rows[r, i] *= weights[r] for r < active_rows, where active_rows is
 * (expert_offsets != nullptr) ? expert_offsets[n_local] : n_rows.
 *   Grid: (ceil(n_rows * row_dim / 256), 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void moe_scale_rows(float          *rows,
								  const float    *weights,
								  const uint32_t *expert_offsets,
								  uint32_t        n_local,
								  uint32_t        n_rows,
								  uint32_t        row_dim)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint32_t active_rows = (expert_offsets != nullptr) ? expert_offsets[n_local] : n_rows;
	const uint64_t total = static_cast<uint64_t>(active_rows) * static_cast<uint64_t>(row_dim);
	if (gid >= total)
		return;
	const uint32_t r = static_cast<uint32_t>(gid / row_dim);
	rows[gid] *= weights[r];
}

/*
 * moe_combine_i32_to_f32: converts L3-resident fixed-point int32 accumulator acc_vram[t, col]
 * into out[t, col], adds the rare overflow-log entries of that column (int64 fixed-point spills and
 * unscaled floats for NaN / +-Inf / out-of-range values, which propagate to out) and zeroes acc_vram
 * in place for the next layer. If more than kHipMoeOvfCap spills were requested the log is incomplete and every
 * output of the combine is NaN. ovf_count is reset by moe_reset_ovf_count once every block has read it.
 * The int64 spills sum exactly in any order; the float entries are summed in double, which keeps the
 * result independent of the (atomic-claim) slot order for all but extreme magnitude spreads.
 * Grid: (ceil(d_model / 256), n_tokens, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void moe_combine_i32_to_f32(
	int32_t              *acc_vram,
	const HipMoeOvfEntry *ovf_log,
	uint32_t             *ovf_count,
	float                *out,
	uint32_t              n_tokens,
	uint32_t              d_model)
{
	const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t t   = blockIdx.y;
	if (col >= d_model || t >= n_tokens)
		return;

	const uint32_t off      = t * d_model + col;
	int64_t        sum      = static_cast<int64_t>(acc_vram[off]);
	double         fp_extra = 0.0;
	acc_vram[off]           = 0;

	const uint32_t n_ovf = ovf_count[0];
	if (__builtin_expect(n_ovf != 0u, 0)) {
		/* Spills past the cap were dropped by hip_moe_acc_add_i32_agent: poison the whole combine rather than emit finite garbage. */
		if (n_ovf > kHipMoeOvfCap) {
			out[off] = __int_as_float(0x7fc00000);
			return;
		}
		for (uint32_t i = 0u; i < n_ovf; i++) {
			if (ovf_log[i].off == off) {
				sum      += ovf_log[i].val;
				fp_extra += static_cast<double>(ovf_log[i].fp_val);
			}
		}
	}
	out[off] = static_cast<float>(static_cast<double>(sum) * kHipMoeAccInv + fp_extra);
}

/* Reset ovf_count[0] = 0 after moe_combine_i32_to_f32 finishes reading it across all blocks. */
extern "C" __global__ __launch_bounds__(32) void moe_reset_ovf_count(uint32_t *ovf_count)
{
	if (threadIdx.x == 0u && blockIdx.x == 0u)
		ovf_count[0] = 0u;
}

#endif /* CINDER_HIP_MOE_GROUP_OPS_HIP */
