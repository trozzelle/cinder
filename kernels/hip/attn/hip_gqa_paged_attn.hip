/*
 * Cinder: kernels/hip/attn/hip_gqa_paged_attn.hip
 *
 * Paged GQA attention and standard Split-K kernels (launch-scalar and graph-indirect).
 */
#ifndef CINDER_HIP_GQA_PAGED_ATTN_HIP
#define CINDER_HIP_GQA_PAGED_ATTN_HIP

#include "hip/core/hip_common.hip"

/* Shared block-range online-softmax core across 4 Wave32 warps (blockDim.x == 128).
 * Resolves phys_blk once per 16-token logical block and reduces partial (m, l, O)
 * across the 4 waves in LDS (4 * hd + 16 floats). */
__device__ __forceinline__ void gqa_paged_block_range(const float    *qh,
						      const uint8_t  *k_pool,
						      const uint8_t  *v_pool,
						      const uint32_t *slot_bt,
						      float          *sh_o,
						      float          *sh_m,
						      float          *sh_l,
						      uint32_t        kvh,
						      uint32_t        n_kv_heads,
						      uint32_t        head_dim,
						      uint32_t        seq_len,
						      uint32_t        b0,
						      uint32_t        b1,
						      uint32_t        min_pos,
						      uint32_t        sid,
						      uint32_t        ring_blocks,
						      uint32_t        kv_type_k,
						      uint32_t        kv_type_v,
						      uint32_t        k_row_bytes,
						      uint32_t        v_row_bytes,
						      float           scale,
						      float           attn_logit_softcap,
						      bool           &have_m_out,
						      float          &m_global_out,
						      float          &l_global_out,
						      float           sg_scale_out[4])
{
	if (head_dim == 128u) {
		gqa_paged_block_range_vec_dispatch<4u>(qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
						       kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks, kv_type_k,
						       kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap,
						       have_m_out, m_global_out, l_global_out,
						       sg_scale_out);
		return;
	}
	if (head_dim == 256u) {
		gqa_paged_block_range_vec_dispatch<8u>(qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
						       kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks, kv_type_k,
						       kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap,
						       have_m_out, m_global_out, l_global_out,
						       sg_scale_out);
		return;
	}
	if (head_dim == 64u) {
		gqa_paged_block_range_vec_dispatch<2u>(qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
						       kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks, kv_type_k,
						       kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap,
						       have_m_out, m_global_out, l_global_out,
						       sg_scale_out);
		return;
	}

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	const bool     rot_k = kv_type_is_rotated(kv_type_k) && ((head_dim & 31u) == 0u);
	const uint32_t n_grp = head_dim >> 5;
	float          q_rot[16];
	if (rot_k && n_grp <= 16u) {
		for (uint32_t g = 0u; g < n_grp; g++)
			q_rot[g] = kv_rht32_forward_wave(qh[(g << 5) + lane], lane);
	}

	float *my_o = sh_o + warp * head_dim;
	for (uint32_t i = lane; i < head_dim; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = -INFINITY;
	float l_sg = 0.0f;

	const uint64_t k_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(k_row_bytes);
	const uint64_t v_blk_stride = static_cast<uint64_t>(KV_BLOCK_SIZE) * static_cast<uint64_t>(v_row_bytes);

	for (uint32_t b = b0; b < b1; b++) {
		const uint32_t phys     = (ring_blocks > 0u) ? (sid * ring_blocks + (b % ring_blocks)) : slot_bt[b];
		const uint32_t tok_base = b << KV_BLOCK_SHIFT;
		const uint32_t rem      = seq_len - tok_base;
		const uint32_t blk_len  = (rem < KV_BLOCK_SIZE) ? rem : KV_BLOCK_SIZE;

		const uint64_t kvh_blk  = static_cast<uint64_t>(phys) * static_cast<uint64_t>(n_kv_heads) +
					  static_cast<uint64_t>(kvh);
		const uint8_t *k_blk    = k_pool + kvh_blk * k_blk_stride;
		const uint8_t *v_blk    = v_pool + kvh_blk * v_blk_stride;

		for (uint32_t off = warp; off < blk_len; off += n_warps) {
			if (tok_base + off < min_pos)
				continue;
			const uint8_t *ks = k_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(k_row_bytes);
			const uint8_t *vs = v_blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(v_row_bytes);

			float dot = 0.0f;
			if (rot_k) {
				for (uint32_t g = 0u; g < n_grp; g++) {
					const uint32_t idx = (g << 5) + lane;
					const float    qv  = (n_grp <= 16u) ? q_rot[g]
									    : kv_rht32_forward_wave(qh[idx], lane);
					dot = fmaf(qv, kv_load_elem(kv_type_k, ks, idx), dot);
				}
			} else {
				for (uint32_t i = lane; i < head_dim; i += 32u)
					dot = fmaf(qh[i], kv_load_elem(kv_type_k, ks, i), dot);
			}
			float sc = warp_sum_32(dot) * scale;
			if (attn_logit_softcap > 0.0f)
				sc = attn_logit_softcap * tanhf(sc / attn_logit_softcap);

			const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
			const float w     = expf(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			for (uint32_t i = lane; i < head_dim; i += 32u)
				my_o[i] = fmaf(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
		}
	}

	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	for (uint32_t k = 0u; k < 4u; k++) {
		if (k < n_warps && sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale_out[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale_out[k] = 0.0f;
		}
	}

	have_m_out   = have_m;
	m_global_out = m_global;
	l_global_out = l_global;
}

__device__ __forceinline__ uint32_t swa_min_key_pos_seq(uint32_t seq_len,
							uint32_t sliding_window,
							uint32_t swa_is_chunked)
{
	if (sliding_window == 0u || seq_len == 0u)
		return 0u;
	if (swa_is_chunked != 0u)
		return ((seq_len - 1u) / sliding_window) * sliding_window;
	return (seq_len > sliding_window) ? (seq_len - sliding_window) : 0u;
}

/* One (head h, item t) of paged GQA attention over the first seq_len cached rows of slot sid. sh_o is the
 * 4 * head_dim float LDS partial buffer; sh_m / sh_l hold 4 floats each. Shared by the launch-scalar kernel and
 * the DecodeStepArgs (_ind) kernel. */
__device__ __forceinline__ void gqa_attention_paged_head(const float    *q,
							 const uint8_t  *k_pool,
							 const uint8_t  *v_pool,
							 const uint32_t *block_tables,
							 const float    *gate,
							 float          *out,
							 float          *sh_o,
							 float          *sh_m,
							 float          *sh_l,
							 uint32_t        h,
							 uint32_t        t,
							 uint32_t        sid,
							 uint32_t        seq_len,
							 uint32_t        q_seq_len,
							 uint32_t        n_heads,
							 uint32_t        n_kv_heads,
							 uint32_t        head_dim,
							 uint32_t        max_blocks_per_slot,
							 uint32_t        kv_type_k,
							 uint32_t        kv_type_v,
							 uint32_t        k_row_bytes,
							 uint32_t        v_row_bytes,
							 uint32_t        has_output_gate,
							 float           scale,
							 float           attn_logit_softcap,
							 uint32_t        sliding_window,
							 uint32_t        ring_blocks,
							 const float    *sinks,
							 uint32_t        has_sinks,
							 uint32_t        swa_is_chunked)
{
	const uint32_t tid        = threadIdx.x;
	const uint32_t tg_size    = blockDim.x;
	const uint32_t n_warps    = tg_size >> 5;
	const uint32_t gqa_ratio  = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh        = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
	const uint32_t total_blks = (seq_len + KV_BLOCK_SIZE - 1u) >> KV_BLOCK_SHIFT;

	const uint64_t q_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				 static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
	const uint32_t *slot_bt = block_tables +
				  static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot);

	bool  have_m   = false;
	float m_global = -INFINITY;
	float l_global = 0.0f;
	float sg_scale[4];

	const uint32_t min_pos = swa_min_key_pos_seq(q_seq_len, sliding_window, swa_is_chunked);
	const uint32_t b_first = min_pos >> KV_BLOCK_SHIFT;

	gqa_paged_block_range(q + q_base, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
			      kvh, n_kv_heads, head_dim, seq_len, b_first, total_blks, min_pos, sid, ring_blocks,
			      kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap,
			      have_m, m_global, l_global, sg_scale);

	const uint32_t lane  = tid & 31u;
	const bool     rot_v = kv_type_is_rotated(kv_type_v) && ((head_dim & 31u) == 0u);
	float o_scale = 0.0f;
	if (has_sinks != 0u) {
		if (have_m) {
			const float s_h   = sinks[h];
			const float m_new = fmaxf(m_global, s_h);
			const float alpha = expf(m_global - m_new);
			const float l_new = l_global * alpha + expf(s_h - m_new);
			o_scale = (l_new > 0.0f) ? (alpha / l_new) : 0.0f;
		}
	} else {
		o_scale = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	}
	for (uint32_t i = tid; i < head_dim; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * head_dim + i], sg_scale[k], acc);
		float val = acc * o_scale;
		if (rot_v)
			val = kv_rht32_inverse_wave(val, lane);
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	const float    *gate,
	float          *out,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        has_output_gate,
	uint32_t        is_batched,
	float           scale,
	float           attn_logit_softcap,
	uint32_t        sliding_window,
	uint32_t        ring_blocks,
	const float    *sinks,
	uint32_t        has_sinks,
	uint32_t        swa_is_chunked,
	const uint32_t *bidir_max_k)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t sid       = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t q_seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);
	uint32_t       seq_len   = q_seq_len;
	if (is_batched == 0u && sliding_window > 0u && bidir_max_k != nullptr) {
		uint32_t       mk         = bidir_max_k[t];
		const uint32_t causal_pos = pos_base + t;
		const uint32_t chunk_end  = pos_base + n_items - 1u;
		if (mk < causal_pos)
			mk = causal_pos;
		if (mk > chunk_end)
			mk = chunk_end;
		seq_len = mk + 1u;
	}

	gqa_attention_paged_head(q, k_pool, v_pool, block_tables, gate, out, sh_o, sh_m, sh_l, h, t, sid,
				 seq_len, q_seq_len, n_heads, n_kv_heads, head_dim, max_blocks_per_slot,
				 kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, has_output_gate, scale,
				 attn_logit_softcap, sliding_window, ring_blocks, sinks, has_sinks,
				 swa_is_chunked);
}

/* gqa_attention_paged_ind: gqa_attention_paged for a HIP Graph decode replay (single sequence). The slot and
 * the visible KV rows come from d_step_args[DECODE_STEP_ARG_SLOT / DECODE_STEP_ARG_N_KV]; item t attends to
 * n_kv + t rows. Same grid, block and dynamic LDS (4 * head_dim floats). */
extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_ind(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	const float    *gate,
	float          *out,
	const uint32_t *d_step_args,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        has_output_gate,
	float           scale,
	float           attn_logit_softcap,
	uint32_t        sliding_window,
	uint32_t        ring_blocks,
	const float    *sinks,
	uint32_t        has_sinks,
	uint32_t        swa_is_chunked)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t seq_len = d_step_args[DECODE_STEP_ARG_N_KV] + t;
	gqa_attention_paged_head(q, k_pool, v_pool, block_tables, gate, out, sh_o, sh_m, sh_l, h, t,
				 d_step_args[DECODE_STEP_ARG_SLOT], seq_len, seq_len,
				 n_heads, n_kv_heads, head_dim, max_blocks_per_slot, kv_type_k, kv_type_v,
				 k_row_bytes, v_row_bytes, has_output_gate, scale, attn_logit_softcap, sliding_window, ring_blocks,
				 sinks, has_sinks, swa_is_chunked);
}

/* One (head h, item t, split) partial of paged split-K attention over the first seq_len cached rows of slot sid;
 * writes the normalized partial output and its (m, l) pair for gqa_splitk_reduce. sh_o / sh_m / sh_l as in
 * gqa_attention_paged_head. Shared by the launch-scalar kernel and the DecodeStepArgs (_ind) kernel. */
__device__ __forceinline__ void gqa_attention_paged_splitk_head(const float    *q,
								const uint8_t  *k_pool,
								const uint8_t  *v_pool,
								const uint32_t *block_tables,
								float          *splitk_o,
								float          *splitk_ml,
								float          *sh_o,
								float          *sh_m,
								float          *sh_l,
								uint32_t        h,
								uint32_t        t,
								uint32_t        split,
								uint32_t        sid,
								uint32_t        seq_len,
								uint32_t        n_heads,
								uint32_t        n_kv_heads,
								uint32_t        head_dim,
								uint32_t        max_blocks_per_slot,
								uint32_t        kv_type_k,
								uint32_t        kv_type_v,
								uint32_t        k_row_bytes,
								uint32_t        v_row_bytes,
								uint32_t        n_splits,
								float           scale,
								float           attn_logit_softcap,
								uint32_t        sliding_window,
								uint32_t        ring_blocks,
								uint32_t        swa_is_chunked)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t n_warps = tg_size >> 5;

	const uint32_t total_blks     = (seq_len + KV_BLOCK_SIZE - 1u) >> KV_BLOCK_SHIFT;
	const uint32_t min_pos        = swa_min_key_pos_seq(seq_len, sliding_window, swa_is_chunked);
	const uint32_t b_first        = min_pos >> KV_BLOCK_SHIFT;
	const uint32_t n_active       = total_blks - b_first;
	const uint32_t blks_per_split = (n_active + n_splits - 1u) / n_splits;
	const uint32_t b0             = b_first + split * blks_per_split;
	const uint32_t b1             = (b0 + blks_per_split < total_blks) ? (b0 + blks_per_split) : total_blks;

	const uint64_t ml_idx = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				 static_cast<uint64_t>(h)) * static_cast<uint64_t>(n_splits) +
				static_cast<uint64_t>(split);

	if (b0 >= total_blks) {
		if (tid == 0u) {
			splitk_ml[ml_idx * 2ull]       = -INFINITY;
			splitk_ml[ml_idx * 2ull + 1ull] = 0.0f;
		}
		return;
	}

	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
	const uint32_t *slot_bt  = block_tables +
				   static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot);

	bool  have_m   = false;
	float m_global = -INFINITY;
	float l_global = 0.0f;
	float sg_scale[4];

	gqa_paged_block_range(q + q_base, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l,
			      kvh, n_kv_heads, head_dim, seq_len, b0, b1, min_pos, sid, ring_blocks,
			      kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap,
			      have_m, m_global, l_global, sg_scale);

	if (tid == 0u) {
		splitk_ml[ml_idx * 2ull]        = have_m ? m_global : -INFINITY;
		splitk_ml[ml_idx * 2ull + 1ull] = l_global;
	}

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	float *o_dst = splitk_o + ml_idx * static_cast<uint64_t>(head_dim);
	for (uint32_t i = tid; i < head_dim; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * head_dim + i], sg_scale[k], acc);
		o_dst[i] = acc * inv_l;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_splitk(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	float          *splitk_o,
	float          *splitk_ml,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        is_batched,
	uint32_t        n_splits,
	float           scale,
	float           attn_logit_softcap,
	uint32_t        sliding_window,
	uint32_t        ring_blocks,
	uint32_t        swa_is_chunked)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 64u || split >= n_splits)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t sid     = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);

	gqa_attention_paged_splitk_head(q, k_pool, v_pool, block_tables, splitk_o, splitk_ml, sh_o, sh_m, sh_l,
					h, t, split, sid, seq_len, n_heads, n_kv_heads, head_dim,
					max_blocks_per_slot, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					n_splits, scale, attn_logit_softcap, sliding_window, ring_blocks, swa_is_chunked);
}

/* gqa_attention_paged_splitk_ind: gqa_attention_paged_splitk for a HIP Graph decode replay (single sequence).
 * The slot and the visible KV rows come from d_step_args[DECODE_STEP_ARG_SLOT / DECODE_STEP_ARG_N_KV]; the
 * split count is fixed by the recording (it sets the grid), splits past the last block write an empty
 * (m = -inf, l = 0) pair that gqa_splitk_reduce skips. Same block and dynamic LDS (4 * head_dim floats). */
extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_splitk_ind(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	float          *splitk_o,
	float          *splitk_ml,
	const uint32_t *d_step_args,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        n_splits,
	float           scale,
	float           attn_logit_softcap,
	uint32_t        sliding_window,
	uint32_t        ring_blocks,
	uint32_t        swa_is_chunked)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 64u || split >= n_splits)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	gqa_attention_paged_splitk_head(q, k_pool, v_pool, block_tables, splitk_o, splitk_ml, sh_o, sh_m, sh_l,
					h, t, split, d_step_args[DECODE_STEP_ARG_SLOT],
					d_step_args[DECODE_STEP_ARG_N_KV] + t, n_heads, n_kv_heads, head_dim,
					max_blocks_per_slot, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					n_splits, scale, attn_logit_softcap, sliding_window, ring_blocks, swa_is_chunked);
}

/*
 * GQA-grouped Split-K FlashDecoding: one 128-thread workgroup handles one (head_group, item, split)
 * of group_sz in [2..4] query heads sharing the same KV head (head_dim in {64, 128, 256}), loading
 * each K and V row once from VRAM and reusing it across the head group in registers. Capping
 * group_sz <= 4 keeps register pressure low for high SM occupancy while covering every GQA ratio
 * divisible by 2, 3, or 4 (e.g. gqa_ratio=4 -> 1 group/kvh, gqa_ratio=8 -> 2 groups/kvh).
 * Dynamic LDS: 4 * head_dim * sizeof(float) bytes (reused for sh_q then sh_o).
 * Emits the exact same splitk_o / splitk_ml layout consumed by gqa_splitk_reduce.
 */

#endif /* CINDER_HIP_GQA_PAGED_ATTN_HIP */
