/*
 * Cinder: kernels/hip/models/qwen4_qsa_attn_ops.hip
 *
 * Qwen4Exp QSA sparse GQA attention and Split-K kernels for HIP/CUDA.
 */
#ifndef CINDER_HIP_QWEN4_QSA_ATTN_OPS_HIP
#define CINDER_HIP_QWEN4_QSA_ATTN_OPS_HIP

#include "hip/core/hip_common.hip"

/* Map logical attended index u into its physical KV sequence position s. */
static __device__ __forceinline__ uint32_t qsa_sparse_token_pos(uint32_t        u,
								bool            is_dense,
								uint32_t        sel_toks,
								uint32_t        tail_start,
								const uint32_t *my_blocks,
								uint32_t        kpool,
								bool            kpool_pow2,
								uint32_t        kpool_shift,
								uint32_t        kpool_mask)
{
	if (is_dense)
		return u;
	if (u < sel_toks) {
		const uint32_t b = kpool_pow2 ? (u >> kpool_shift) : (u / kpool);
		const uint32_t r = kpool_pow2 ? (u & kpool_mask) : (u % kpool);
		return (kpool_pow2 ? (my_blocks[b] << kpool_shift) : (my_blocks[b] * kpool)) + r;
	}
	return tail_start + (u - sel_toks);
}

/*
 * Shared sparse-GQA online-softmax accumulator over attended positions [u0, u1).
 * Keeps Q and O in VGPRs for head_dim <= 256 (zero LDS traffic per token)
 * and avoids integer division when kpool is a power of two.
 */
static __device__ __forceinline__ void gqa_sparse_range_accum(const float    *qh,
							      const uint8_t  *k_pool,
							      const uint8_t  *v_pool,
							      const uint32_t *my_blocks,
							      const uint32_t *slot_bt,
							      float          *sh_o,
							      float          *sh_m,
							      float          *sh_l,
							      bool            is_dense,
							      uint32_t        kpool,
							      uint32_t        sel_toks,
							      uint32_t        tail_start,
							      uint32_t        u0,
							      uint32_t        u1,
							      uint32_t        kvh,
							      uint32_t        n_kv_heads,
							      uint32_t        hd,
							      uint32_t        kv_type_k,
							      uint32_t        kv_type_v,
							      uint32_t        k_row_bytes,
							      uint32_t        v_row_bytes,
							      float           scale,
							      uint32_t        warp,
							      uint32_t        lane,
							      uint32_t        n_warps)
{
	const bool     kpool_pow2  = (kpool > 0u) && ((kpool & (kpool - 1u)) == 0u);
	const uint32_t kpool_shift = kpool_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int>(kpool)) - 1) : 0u;
	const uint32_t kpool_mask  = kpool - 1u;

	float *my_o = sh_o + warp * hd;
	float  m_sg = -INFINITY;
	float  l_sg = 0.0f;

	if (hd <= 256u) {
		const uint32_t n_vec     = (hd + 31u) >> 5;
		const bool     aligned32 = ((hd & 31u) == 0u);
		float q_reg[8];
		float o_reg[8];
		for (uint32_t j = 0u; j < n_vec; j++) {
			const uint32_t idx = lane + (j << 5);
			q_reg[j] = (aligned32 || idx < hd) ? qh[idx] : 0.0f;
			o_reg[j] = 0.0f;
		}
		if (kv_type_is_rotated(kv_type_k) && aligned32) {
			for (uint32_t j = 0u; j < n_vec; j++)
				q_reg[j] = kv_rht32_forward_wave(q_reg[j], lane);
		}
		const bool f16_k = (kv_type_k == KV_TYPE_F16);
		const bool f16_v = (kv_type_v == KV_TYPE_F16);

		for (uint32_t u = u0 + warp; u < u1; u += n_warps) {
			const uint32_t s = qsa_sparse_token_pos(u, is_dense, sel_toks, tail_start, my_blocks,
								kpool, kpool_pow2, kpool_shift, kpool_mask);
			const uint32_t phys       = slot_bt[s >> KV_BLOCK_SHIFT];
			const uint32_t off_in_blk = s & (KV_BLOCK_SIZE - 1u);
			const uint8_t *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
			const uint8_t *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);

			float d_acc = 0.0f;
			if (f16_k) {
				const gpu_f16 *kh = reinterpret_cast<const gpu_f16 *>(ks);
				for (uint32_t j = 0u; j < n_vec; j++) {
					const uint32_t idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						d_acc = fmaf(q_reg[j], gpu_f16_to_f32(kh[idx]), d_acc);
				}
			} else {
				for (uint32_t j = 0u; j < n_vec; j++) {
					const uint32_t idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						d_acc = fmaf(q_reg[j], kv_load_elem(kv_type_k, ks, idx), d_acc);
				}
			}
			const float sc = warp_sum_32(d_acc) * scale;

			const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
			const float w     = expf(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			if (f16_v) {
				const gpu_f16 *vh = reinterpret_cast<const gpu_f16 *>(vs);
				for (uint32_t j = 0u; j < n_vec; j++) {
					const uint32_t idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						o_reg[j] = fmaf(w, gpu_f16_to_f32(vh[idx]), o_reg[j] * alpha);
				}
			} else {
				for (uint32_t j = 0u; j < n_vec; j++) {
					const uint32_t idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						o_reg[j] = fmaf(w, kv_load_elem(kv_type_v, vs, idx), o_reg[j] * alpha);
				}
			}
		}

		for (uint32_t j = 0u; j < n_vec; j++) {
			const uint32_t idx = lane + (j << 5);
			if (aligned32 || idx < hd)
				my_o[idx] = o_reg[j];
		}
	} else {
		const bool     rot_k = kv_type_is_rotated(kv_type_k) && ((hd & 31u) == 0u);
		const uint32_t n_grp = hd >> 5;
		float          q_rot[16];
		if (rot_k && n_grp <= 16u) {
			for (uint32_t g = 0u; g < n_grp; g++)
				q_rot[g] = kv_rht32_forward_wave(qh[(g << 5) + lane], lane);
		}
		for (uint32_t i = lane; i < hd; i += 32u)
			my_o[i] = 0.0f;

		for (uint32_t u = u0 + warp; u < u1; u += n_warps) {
			const uint32_t s = qsa_sparse_token_pos(u, is_dense, sel_toks, tail_start, my_blocks,
								kpool, kpool_pow2, kpool_shift, kpool_mask);
			const uint32_t phys       = slot_bt[s >> KV_BLOCK_SHIFT];
			const uint32_t off_in_blk = s & (KV_BLOCK_SIZE - 1u);
			const uint8_t *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
			const uint8_t *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);

			float d_acc = 0.0f;
			if (rot_k) {
				for (uint32_t g = 0u; g < n_grp; g++) {
					const uint32_t idx = (g << 5) + lane;
					const float    qv  = (n_grp <= 16u) ? q_rot[g]
									    : kv_rht32_forward_wave(qh[idx], lane);
					d_acc = fmaf(qv, kv_load_elem(kv_type_k, ks, idx), d_acc);
				}
			} else {
				for (uint32_t i = lane; i < hd; i += 32u)
					d_acc = fmaf(qh[i], kv_load_elem(kv_type_k, ks, i), d_acc);
			}
			const float sc = warp_sum_32(d_acc) * scale;

			const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
			const float w     = expf(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			for (uint32_t i = lane; i < hd; i += 32u)
				my_o[i] = fmaf(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
		}
	}

	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

}

/*
 * gqa_attention_sparse:
 *   Grid: (n_heads, n_tokens, 1), Block: (128, 1, 1) (4 wave32 warps)
 *   Dynamic shared memory: 4 * head_dim * sizeof(float)
 */
static __device__ __forceinline__ void gqa_attention_sparse_impl(const float    *q,
								 const uint8_t  *k_pool,
								 const uint8_t  *v_pool,
								 const uint32_t *block_tables,
								 const float    *gate,
								 const uint32_t *sel_blocks,
								 const uint32_t *sel_counts,
								 float          *out,
								 uint32_t        n_tokens,
								 uint32_t        n_heads,
								 uint32_t        n_kv_heads,
								 uint32_t        head_dim,
								 uint32_t        slot_id,
								 uint32_t        pos,
								 uint32_t        max_blocks_per_slot,
								 uint32_t        kv_type_k,
								 uint32_t        kv_type_v,
								 uint32_t        k_row_bytes,
								 uint32_t        v_row_bytes,
								 uint32_t        has_output_gate,
								 uint32_t        kpool,
								 uint32_t        max_select_blocks,
								 float           scale)
{
	const uint32_t h       = blockIdx.x;
	const uint32_t t       = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (h >= n_heads || t >= n_tokens)
		return;

	extern __shared__ float sh_sparse_o[];

	const uint32_t hd        = head_dim;
	const uint32_t seq_len   = pos + t + 1u;
	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
	const float   *qh        = q + q_base;
	const uint32_t *slot_bt  = block_tables +
				   static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(max_blocks_per_slot);

	const uint32_t k_sel         = sel_counts[t];
	const bool     is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint32_t n_full_blocks = seq_len / kpool;
	const uint32_t tail_start    = n_full_blocks * kpool;
	const uint32_t tail_len      = seq_len - tail_start;
	const uint32_t sel_toks      = is_dense ? seq_len : (k_sel * kpool);
	const uint32_t total_attend  = is_dense ? seq_len : (sel_toks + tail_len);
	const uint32_t *my_blocks    = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_select_blocks);

	__shared__ float sh_m[4];
	__shared__ float sh_l[4];
	gqa_sparse_range_accum(qh, k_pool, v_pool, my_blocks, slot_bt, sh_sparse_o, sh_m, sh_l,
			       is_dense, kpool, sel_toks, tail_start, 0u, total_attend,
			       kvh, n_kv_heads, hd, kv_type_k, kv_type_v,
			       k_row_bytes, v_row_bytes, scale, warp, lane, n_warps);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[4];
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	const bool rot_v = kv_type_is_rotated(kv_type_v) && ((hd & 31u) == 0u);
	for (uint32_t i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_sparse_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (rot_v)
			val = kv_rht32_inverse_wave(val, lane);
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_sparse(const float    *q,
						const uint8_t  *k_pool,
						const uint8_t  *v_pool,
						const uint32_t *block_tables,
						const float    *gate,
						const uint32_t *sel_blocks,
						const uint32_t *sel_counts,
						float          *out,
						uint32_t        n_tokens,
						uint32_t        n_heads,
						uint32_t        n_kv_heads,
						uint32_t        head_dim,
						uint32_t        slot_id,
						uint32_t        pos,
						uint32_t        max_blocks_per_slot,
						uint32_t        kv_type_k,
						uint32_t        kv_type_v,
						uint32_t        k_row_bytes,
						uint32_t        v_row_bytes,
						uint32_t        has_output_gate,
						uint32_t        kpool,
						uint32_t        max_select_blocks,
						float           scale)
{
	gqa_attention_sparse_impl(q, k_pool, v_pool, block_tables, gate, sel_blocks, sel_counts, out,
				  n_tokens, n_heads, n_kv_heads, head_dim, slot_id, pos,
				  max_blocks_per_slot, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
				  has_output_gate, kpool, max_select_blocks, scale);
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_sparse_ind(const float    *q,
						    const uint8_t  *k_pool,
						    const uint8_t  *v_pool,
						    const uint32_t *block_tables,
						    const float    *gate,
						    const uint32_t *sel_blocks,
						    const uint32_t *sel_counts,
						    float          *out,
						    const uint32_t *d_step_args,
						    uint32_t        n_tokens,
						    uint32_t        n_heads,
						    uint32_t        n_kv_heads,
						    uint32_t        head_dim,
						    uint32_t        max_blocks_per_slot,
						    uint32_t        kv_type_k,
						    uint32_t        kv_type_v,
						    uint32_t        k_row_bytes,
						    uint32_t        v_row_bytes,
						    uint32_t        has_output_gate,
						    uint32_t        kpool,
						    uint32_t        max_select_blocks,
						    float           scale)
{
	gqa_attention_sparse_impl(q, k_pool, v_pool, block_tables, gate, sel_blocks, sel_counts, out,
				  n_tokens, n_heads, n_kv_heads, head_dim,
				  d_step_args[DECODE_STEP_ARG_SLOT], d_step_args[DECODE_STEP_ARG_POS],
				  max_blocks_per_slot, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
				  has_output_gate, kpool, max_select_blocks, scale);
}

/*
 * gqa_attention_sparse_splitk:
 *   Pass 1 of Split-K sparse GQA decode; pairs with gqa_splitk_reduce.
 *   Grid: (n_heads, n_tokens, n_splits), Block: (128, 1, 1) (4 wave32 warps)
 *   Dynamic shared memory: 4 * head_dim * sizeof(float)
 */
static __device__ __forceinline__ void gqa_attention_sparse_splitk_impl(
						const float    *q,
						const uint8_t  *k_pool,
						const uint8_t  *v_pool,
						const uint32_t *block_tables,
						const uint32_t *sel_blocks,
						const uint32_t *sel_counts,
						float          *splitk_o,
						float          *splitk_ml,
						uint32_t        n_tokens,
						uint32_t        n_heads,
						uint32_t        n_kv_heads,
						uint32_t        head_dim,
						uint32_t        slot_id,
						uint32_t        pos,
						uint32_t        max_blocks_per_slot,
						uint32_t        kv_type_k,
						uint32_t        kv_type_v,
						uint32_t        k_row_bytes,
						uint32_t        v_row_bytes,
						uint32_t        kpool,
						uint32_t        max_select_blocks,
						uint32_t        n_splits,
						float           scale)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_tokens || n_splits == 0u || n_splits > 32u || split >= n_splits)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	const uint32_t seq_len       = pos + t + 1u;
	const uint32_t k_sel         = sel_counts[t];
	const bool     is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint32_t n_full_blocks = seq_len / kpool;
	const uint32_t tail_start    = n_full_blocks * kpool;
	const uint32_t tail_len      = seq_len - tail_start;
	const uint32_t sel_toks      = is_dense ? seq_len : (k_sel * kpool);
	const uint32_t total_attend  = is_dense ? seq_len : (sel_toks + tail_len);

	const uint32_t toks_per_split = (total_attend + n_splits - 1u) / n_splits;
	const uint32_t u0             = split * toks_per_split;
	const uint64_t split_idx      = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
					 static_cast<uint64_t>(h)) * static_cast<uint64_t>(n_splits) +
					static_cast<uint64_t>(split);

	if (u0 >= total_attend) {
		if (tid == 0u) {
			splitk_ml[split_idx * 2ull]       = -INFINITY;
			splitk_ml[split_idx * 2ull + 1ull] = 0.0f;
		}
		return;
	}

	const uint32_t u1        = (u0 + toks_per_split < total_attend) ? (u0 + toks_per_split) : total_attend;
	const uint32_t hd        = head_dim;
	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
	const float   *qh        = q + q_base;
	const uint32_t *slot_bt  = block_tables +
				   static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(max_blocks_per_slot);
	const uint32_t *my_blocks = sel_blocks + static_cast<uint64_t>(t) * static_cast<uint64_t>(max_select_blocks);

	extern __shared__ float sh_sparse_sk_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];
	gqa_sparse_range_accum(qh, k_pool, v_pool, my_blocks, slot_bt, sh_sparse_sk_o, sh_m, sh_l,
			       is_dense, kpool, sel_toks, tail_start, u0, u1,
			       kvh, n_kv_heads, hd, kv_type_k, kv_type_v,
			       k_row_bytes, v_row_bytes, scale, warp, lane, n_warps);

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[4];
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}

	if (tid == 0u) {
		splitk_ml[split_idx * 2ull]       = have_m ? m_global : -INFINITY;
		splitk_ml[split_idx * 2ull + 1ull] = l_global;
	}

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	float *o_dst = splitk_o + split_idx * static_cast<uint64_t>(hd);
	for (uint32_t i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_sparse_sk_o[k * hd + i], sg_scale[k], acc);
		o_dst[i] = acc * inv_l;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_sparse_splitk(
						const float    *q,
						const uint8_t  *k_pool,
						const uint8_t  *v_pool,
						const uint32_t *block_tables,
						const uint32_t *sel_blocks,
						const uint32_t *sel_counts,
						float          *splitk_o,
						float          *splitk_ml,
						uint32_t        n_tokens,
						uint32_t        n_heads,
						uint32_t        n_kv_heads,
						uint32_t        head_dim,
						uint32_t        slot_id,
						uint32_t        pos,
						uint32_t        max_blocks_per_slot,
						uint32_t        kv_type_k,
						uint32_t        kv_type_v,
						uint32_t        k_row_bytes,
						uint32_t        v_row_bytes,
						uint32_t        kpool,
						uint32_t        max_select_blocks,
						uint32_t        n_splits,
						float           scale)
{
	gqa_attention_sparse_splitk_impl(q, k_pool, v_pool, block_tables, sel_blocks, sel_counts,
					 splitk_o, splitk_ml, n_tokens, n_heads, n_kv_heads, head_dim,
					 slot_id, pos, max_blocks_per_slot, kv_type_k, kv_type_v,
					 k_row_bytes, v_row_bytes, kpool, max_select_blocks, n_splits, scale);
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_sparse_splitk_ind(
						const float    *q,
						const uint8_t  *k_pool,
						const uint8_t  *v_pool,
						const uint32_t *block_tables,
						const uint32_t *sel_blocks,
						const uint32_t *sel_counts,
						float          *splitk_o,
						float          *splitk_ml,
						const uint32_t *d_step_args,
						uint32_t        n_tokens,
						uint32_t        n_heads,
						uint32_t        n_kv_heads,
						uint32_t        head_dim,
						uint32_t        max_blocks_per_slot,
						uint32_t        kv_type_k,
						uint32_t        kv_type_v,
						uint32_t        k_row_bytes,
						uint32_t        v_row_bytes,
						uint32_t        kpool,
						uint32_t        max_select_blocks,
						uint32_t        n_splits,
						float           scale)
{
	gqa_attention_sparse_splitk_impl(q, k_pool, v_pool, block_tables, sel_blocks, sel_counts,
					 splitk_o, splitk_ml, n_tokens, n_heads, n_kv_heads, head_dim,
					 d_step_args[DECODE_STEP_ARG_SLOT], d_step_args[DECODE_STEP_ARG_POS],
					 max_blocks_per_slot, kv_type_k, kv_type_v,
					 k_row_bytes, v_row_bytes, kpool, max_select_blocks, n_splits, scale);
}

#endif /* CINDER_HIP_QWEN4_QSA_ATTN_OPS_HIP */
