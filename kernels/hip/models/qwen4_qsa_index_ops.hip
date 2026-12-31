/*
 * Cinder: kernels/hip/models/qwen4_qsa_index_ops.hip
 *
 * Qwen4Exp QSA (Sparse Indexer Attention) key write, pooling, and block selection kernels.
 */
#ifndef CINDER_HIP_QWEN4_QSA_INDEX_OPS_HIP
#define CINDER_HIP_QWEN4_QSA_INDEX_OPS_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 12. Qwen4Exp QSA (Sparse Indexer Attention) Kernels                        */
/* -------------------------------------------------------------------------- */

static __device__ __forceinline__ void qsa_write_raw_k_impl(const float *k_idx,
							    float       *idx_k_raw,
							    uint32_t     n_tokens,
							    uint32_t     idx_dim,
							    uint32_t     pos)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * idx_dim;
	if (gid >= total)
		return;
	const uint32_t t = gid / idx_dim;
	const uint32_t d = gid % idx_dim;
	idx_k_raw[static_cast<uint64_t>(pos + t) * static_cast<uint64_t>(idx_dim) + d] = k_idx[gid];
}

extern "C" __global__ __launch_bounds__(256) void qsa_write_raw_k(const float *k_idx,
					   float       *idx_k_raw,
					   uint32_t     n_tokens,
					   uint32_t     idx_dim,
					   uint32_t     pos)
{
	qsa_write_raw_k_impl(k_idx, idx_k_raw, n_tokens, idx_dim, pos);
}

extern "C" __global__ __launch_bounds__(256) void qsa_write_raw_k_ind(const float    *k_idx,
					       float          *idx_k_raw,
					       const uint32_t *d_step_args,
					       uint32_t        n_tokens,
					       uint32_t        idx_dim)
{
	qsa_write_raw_k_impl(k_idx, idx_k_raw, n_tokens, idx_dim, d_step_args[DECODE_STEP_ARG_POS]);
}

/*
 * qsa_pool_keys:
 *   Grid: (n_blocks, 1, 1), Block: (128, 1, 1)
 *   Dynamic shared memory: idx_dim * sizeof(float)
 */
static __device__ __forceinline__ void qsa_pool_keys_impl(const float *idx_k_raw,
							  const float *k_norm_w,
							  float       *idx_k_pool,
							  uint32_t     b_start,
							  uint32_t     n_blocks,
							  uint32_t     kpool,
							  uint32_t     idx_dim,
							  uint32_t     idx_rdim,
							  uint32_t     has_norm,
							  float        eps,
							  float        rope_theta)
{
	const uint32_t bi      = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (bi >= n_blocks)
		return;

	extern __shared__ float k_sh[];
	__shared__ float sh_red[32];

	const uint32_t b = b_start + bi;
	const uint64_t raw_base = static_cast<uint64_t>(b) * static_cast<uint64_t>(kpool) *
				  static_cast<uint64_t>(idx_dim);
	const float inv_kp = 1.0f / static_cast<float>(kpool);

	float ss = 0.0f;
	for (uint32_t d = tid; d < idx_dim; d += tg_size) {
		float acc = 0.0f;
		for (uint32_t m = 0u; m < kpool; m++)
			acc += idx_k_raw[raw_base + static_cast<uint64_t>(m) * idx_dim + d];
		const float mv = acc * inv_kp;
		k_sh[d] = mv;
		ss = fmaf(mv, mv, ss);
	}

	if (has_norm != 0u) {
		ss = wave32_sum(ss);
		if (lane == 0u)
			sh_red[warp] = ss;
		__syncthreads();
		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_red[0] = rsqrtf(v / static_cast<float>(idx_dim) + eps);
		}
		__syncthreads();
		const float inv = sh_red[0];
		for (uint32_t d = tid; d < idx_dim; d += tg_size)
			k_sh[d] = k_sh[d] * inv * k_norm_w[d];
	}
	__syncthreads();

	/* NeoX RoPE at position b * kpool */
	const uint32_t half_r = idx_rdim >> 1;
	const float pos_f = static_cast<float>(b * kpool);
	for (uint32_t i = tid; i < half_r; i += tg_size) {
		const float freq = 1.0f / powf(rope_theta, 2.0f * static_cast<float>(i) / static_cast<float>(idx_rdim));
		const float ang  = pos_f * freq;
		const float c    = cosf(ang);
		const float s    = sinf(ang);
		const float x0   = k_sh[i];
		const float x1   = k_sh[i + half_r];
		k_sh[i]          = x0 * c - x1 * s;
		k_sh[i + half_r] = x0 * s + x1 * c;
	}
	__syncthreads();

	float *dst = idx_k_pool + static_cast<uint64_t>(b) * static_cast<uint64_t>(idx_dim);
	for (uint32_t d = tid; d < idx_dim; d += tg_size)
		dst[d] = k_sh[d];
}

extern "C" __global__ __launch_bounds__(256) void qsa_pool_keys(const float *idx_k_raw,
					 const float *k_norm_w,
					 float       *idx_k_pool,
					 uint32_t     b_start,
					 uint32_t     n_blocks,
					 uint32_t     kpool,
					 uint32_t     idx_dim,
					 uint32_t     idx_rdim,
					 uint32_t     has_norm,
					 float        eps,
					 float        rope_theta)
{
	qsa_pool_keys_impl(idx_k_raw, k_norm_w, idx_k_pool, b_start, n_blocks, kpool,
			   idx_dim, idx_rdim, has_norm, eps, rope_theta);
}

/*
 * qsa_pool_keys_ind:
 *   Single-token HIP Graph decode replay wrapper (Grid: (1, 1, 1)). Pools the newly completed
 *   block pos / kpool on the 1-in-kpool step where (pos + 1) % kpool == 0; no-op otherwise.
 */
extern "C" __global__ __launch_bounds__(256) void qsa_pool_keys_ind(const float    *idx_k_raw,
					     const float    *k_norm_w,
					     float          *idx_k_pool,
					     const uint32_t *d_step_args,
					     uint32_t        kpool,
					     uint32_t        idx_dim,
					     uint32_t        idx_rdim,
					     uint32_t        has_norm,
					     float           eps,
					     float           rope_theta)
{
	const uint32_t pos = d_step_args[DECODE_STEP_ARG_POS];
	if (kpool == 0u || ((pos + 1u) % kpool) != 0u)
		return;
	qsa_pool_keys_impl(idx_k_raw, k_norm_w, idx_k_pool, pos / kpool, 1u, kpool,
			   idx_dim, idx_rdim, has_norm, eps, rope_theta);
}

/*
 * qsa_select_blocks:
 *   Grid: (n_tokens, 1, 1), Block: (256, 1, 1)
 */
static __device__ __forceinline__ void qsa_select_blocks_impl(const float *q_idx,
							      const float *idx_k_pool,
							      float       *scores_buf,
							      uint32_t    *sel_blocks,
							      uint32_t    *sel_counts,
							      uint32_t     n_tokens,
							      uint32_t     pos,
							      uint32_t     idx_n_heads,
							      uint32_t     idx_dim,
							      uint32_t     kpool,
							      uint32_t     top_k_tok,
							      uint32_t     n_select_blocks,
							      uint32_t     max_blocks,
							      float        scale)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;

	if (t >= n_tokens)
		return;

	const uint32_t seq_len = pos + t + 1u;
	if (seq_len <= top_k_tok) {
		if (tid == 0u)
			sel_counts[t] = 0xFFFFFFFFu;
		return;
	}

	const uint32_t n_full_blocks = seq_len / kpool;
	const uint32_t k_sel = (n_select_blocks < n_full_blocks) ? n_select_blocks : n_full_blocks;
	uint32_t *dst = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(n_select_blocks);
	if (k_sel == 0u) {
		if (tid == 0u)
			sel_counts[t] = 0u;
		return;
	}
	if (k_sel == n_full_blocks) {
		for (uint32_t b = tid; b < n_full_blocks; b += tg_size)
			dst[b] = b;
		if (tid == 0u)
			sel_counts[t] = k_sel;
		return;
	}

	float       *sc_row = scores_buf + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_blocks);
	const float *qt     = q_idx + static_cast<uint64_t>(t) * static_cast<uint64_t>(idx_n_heads) *
			      static_cast<uint64_t>(idx_dim);

	/* 1. Compute block scores in parallel */
	for (uint32_t b = tid; b < n_full_blocks; b += tg_size) {
		const float *kb = idx_k_pool + static_cast<uint64_t>(b) * static_cast<uint64_t>(idx_dim);
		float s_sum = 0.0f;
		for (uint32_t h = 0u; h < idx_n_heads; h++) {
			const float *qh = qt + static_cast<uint64_t>(h) * static_cast<uint64_t>(idx_dim);
			float d_acc = 0.0f;
			for (uint32_t d = 0u; d < idx_dim; d++)
				d_acc = fmaf(qh[d], kb[d], d_acc);
			if (d_acc > 0.0f)
				s_sum += d_acc;
		}
		const float sc = s_sum * scale;
		sc_row[b] = (sc == 0.0f) ? 0.0f : sc;
	}
	__syncthreads();

	/* 2. 4-pass 256-bin LDS radix select of the k_sel-th largest score */
	__shared__ uint32_t sh_hist[CINDER_SELECT_RADIX_BINS];
	__shared__ uint32_t sh_warp_tot[8];
	__shared__ uint32_t sh_pick[2];
	uint32_t prefix = 0u;
	uint32_t mask   = 0u;
	uint32_t k_rem  = k_sel;
	for (uint32_t pass = 0u; pass < 4u; pass++) {
		const uint32_t shift = 24u - 8u * pass;
		for (uint32_t i = tid; i < CINDER_SELECT_RADIX_BINS; i += tg_size)
			sh_hist[i] = 0u;
		__syncthreads();
		for (uint32_t b = tid; b < n_full_blocks; b += tg_size) {
			const uint32_t key = cinder_ordered_float_key(sc_row[b]);
			if ((key & mask) == prefix)
				atomicAdd(&sh_hist[(key >> shift) & 0xFFu], 1u);
		}
		__syncthreads();
		if (tid == 0u) {
			uint32_t cum = 0u;
			uint32_t dig = 0u;
			for (int dg = static_cast<int>(CINDER_SELECT_RADIX_BINS) - 1; dg >= 0; dg--) {
				const uint32_t c = sh_hist[dg];
				if (cum + c >= k_rem) {
					dig = static_cast<uint32_t>(dg);
					break;
				}
				cum += c;
			}
			sh_pick[0] = dig;
			sh_pick[1] = k_rem - cum;
		}
		__syncthreads();
		prefix |= sh_pick[0] << shift;
		mask   |= 0xFFu << shift;
		k_rem   = sh_pick[1];
	}

	/* 3. Ascending-order compaction via wave32 ballot + 8-warp LDS scan (4 barriers/chunk) */
	const uint32_t wave    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_waves = tg_size >> 5;
	uint32_t eq_before  = 0u;
	uint32_t sel_before = 0u;
	for (uint32_t base = 0u; base < n_full_blocks; base += tg_size) {
		const uint32_t b     = base + tid;
		const bool     valid = b < n_full_blocks;
		const uint32_t key   = valid ? cinder_ordered_float_key(sc_row[b]) : 0u;
		const bool     is_gt = valid && key > prefix;
		const bool     is_eq = valid && key == prefix;

		uint32_t       eq_total = 0u;
		const uint32_t eq_ex    = cinder_tg_excl_scan_bit(is_eq, sh_warp_tot, wave, lane, n_waves, eq_total);

		const bool     take      = is_gt || (is_eq && (eq_before + eq_ex) < k_rem);
		uint32_t       sel_total = 0u;
		const uint32_t sel_ex    = cinder_tg_excl_scan_bit(take, sh_warp_tot, wave, lane, n_waves, sel_total);

		if (take)
			dst[sel_before + sel_ex] = b;
		eq_before  += eq_total;
		sel_before += sel_total;
	}
	if (tid == 0u)
		sel_counts[t] = k_sel;
}

extern "C" __global__ __launch_bounds__(256) void qsa_select_blocks(const float *q_idx,
					     const float *idx_k_pool,
					     float       *scores_buf,
					     uint32_t    *sel_blocks,
					     uint32_t    *sel_counts,
					     uint32_t     n_tokens,
					     uint32_t     pos,
					     uint32_t     idx_n_heads,
					     uint32_t     idx_dim,
					     uint32_t     kpool,
					     uint32_t     top_k_tok,
					     uint32_t     n_select_blocks,
					     uint32_t     max_blocks,
					     float        scale)
{
	qsa_select_blocks_impl(q_idx, idx_k_pool, scores_buf, sel_blocks, sel_counts,
			       n_tokens, pos, idx_n_heads, idx_dim, kpool,
			       top_k_tok, n_select_blocks, max_blocks, scale);
}

extern "C" __global__ __launch_bounds__(256) void qsa_select_blocks_ind(const float    *q_idx,
						 const float    *idx_k_pool,
						 float          *scores_buf,
						 uint32_t       *sel_blocks,
						 uint32_t       *sel_counts,
						 const uint32_t *d_step_args,
						 uint32_t        n_tokens,
						 uint32_t        idx_n_heads,
						 uint32_t        idx_dim,
						 uint32_t        kpool,
						 uint32_t        top_k_tok,
						 uint32_t        n_select_blocks,
						 uint32_t        max_blocks,
						 float           scale)
{
	qsa_select_blocks_impl(q_idx, idx_k_pool, scores_buf, sel_blocks, sel_counts,
			       n_tokens, d_step_args[DECODE_STEP_ARG_POS], idx_n_heads, idx_dim, kpool,
			       top_k_tok, n_select_blocks, max_blocks, scale);
}

#endif /* CINDER_HIP_QWEN4_QSA_INDEX_OPS_HIP */
