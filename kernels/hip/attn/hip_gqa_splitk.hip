/*
 * Cinder: kernels/hip/attn/hip_gqa_splitk.hip
 *
 * Grouped-Q paged Split-K FlashDecoding and gqa_splitk_reduce kernels for HIP/CUDA.
 */
#ifndef CINDER_HIP_GQA_SPLITK_HIP
#define CINDER_HIP_GQA_SPLITK_HIP

#include "hip/core/hip_common.hip"

__device__ __forceinline__ uint32_t gqa_group_size_dev(uint32_t gqa_ratio)
{
	if (gqa_ratio <= 4u)
		return gqa_ratio;
	if ((gqa_ratio % 4u) == 0u)
		return 4u;
	if ((gqa_ratio % 3u) == 0u)
		return 3u;
	if ((gqa_ratio % 2u) == 0u)
		return 2u;
	return 1u;
}

template <uint32_t E, uint32_t MAX_GQ, uint32_t KV_K, uint32_t KV_V>
__device__ __forceinline__ void gqa_paged_splitk_gqa_core(const float    *q,
							  const uint8_t  *k_pool,
							  const uint8_t  *v_pool,
							  const uint32_t *slot_bt,
							  float          *splitk_o,
							  float          *splitk_ml,
							  float          *sh_buf,
							  float          *sh_m,
							  float          *sh_l,
							  uint32_t        kvh,
							  uint32_t        h0,
							  uint32_t        gqa_ratio,
							  uint32_t        t,
							  uint32_t        split,
							  uint32_t        seq_len,
							  uint32_t        n_heads,
							  uint32_t        n_kv_heads,
							  uint32_t        b0,
							  uint32_t        b1,
							  uint32_t        min_pos,
							  uint32_t        sid,
							  uint32_t        ring_blocks,
							  uint32_t        kv_type_k,
							  uint32_t        kv_type_v,
							  uint32_t        k_row_bytes,
							  uint32_t        v_row_bytes,
							  uint32_t        n_splits,
							  float           scale,
							  float           attn_logit_softcap)
{
	constexpr uint32_t HD     = 32u * E;
	constexpr float    kLog2E = 1.4426950408889634f;
	constexpr float    kLn2   = 0.6931471805599453f;

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	/* Stage all gqa_ratio scaled Q rows into bank-conflict-free sh_q[(g*E + j)*32 + lane]. */
	const float scale_log2 = scale * kLog2E;
	for (uint32_t g = warp; g < gqa_ratio; g += n_warps) {
		const uint64_t q_off = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
					static_cast<uint64_t>(h0 + g)) * static_cast<uint64_t>(HD);
		float q_tmp[E];
		q_load_vec<E>(q + q_off, q_tmp, kv_type_k, scale_log2, lane);
#pragma unroll
		for (uint32_t j = 0u; j < E; j++)
			sh_buf[(g * E + j) * 32u + lane] = q_tmp[j];
	}
	__syncthreads();

	float m_sg[MAX_GQ];
	float l_sg[MAX_GQ];
	float o_reg[MAX_GQ][E];
#pragma unroll
	for (uint32_t g = 0u; g < MAX_GQ; g++) {
		m_sg[g] = -INFINITY;
		l_sg[g] = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < E; j++)
			o_reg[g][j] = 0.0f;
	}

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

			float kv[E];
			kv_load_vec_t<E, KV_K>(kv_type_k, ks, kv, lane);

			float a_g[MAX_GQ];
			float w_g[MAX_GQ];
#pragma unroll
			for (uint32_t g = 0u; g < MAX_GQ; g++) {
				if (g >= gqa_ratio)
					break;
				float dot = 0.0f;
#pragma unroll
				for (uint32_t j = 0u; j < E; j++)
					dot = fmaf(sh_buf[(g * E + j) * 32u + lane], kv[j], dot);
				float sc = warp_sum_32(dot);
				if (attn_logit_softcap > 0.0f)
					sc = (attn_logit_softcap * kLog2E) * tanhf((sc * kLn2) / attn_logit_softcap);
				const float m_new = (l_sg[g] > 0.0f) ? fmaxf(m_sg[g], sc) : sc;
				const float alpha = (l_sg[g] > 0.0f) ? exp2f(m_sg[g] - m_new) : 0.0f;
				const float w     = exp2f(sc - m_new);
				l_sg[g]           = l_sg[g] * alpha + w;
				m_sg[g]           = m_new;
				a_g[g]            = alpha;
				w_g[g]            = w;
			}

			kv_load_vec_t<E, KV_V>(kv_type_v, vs, kv, lane);
#pragma unroll
			for (uint32_t g = 0u; g < MAX_GQ; g++) {
				if (g >= gqa_ratio)
					break;
				const float alpha = a_g[g];
				const float w     = w_g[g];
#pragma unroll
				for (uint32_t j = 0u; j < E; j++)
					o_reg[g][j] = fmaf(w, kv[j], o_reg[g][j] * alpha);
			}
		}
	}

	/* Finish all sh_q reads before reusing sh_buf as 4 * HD partial reduction buffer sh_o. */
	__syncthreads();

	const bool v_is_contig = !kv_type_uses_group32((KV_V == KV_TYPE_MIXED) ? kv_type_v : KV_V);
	float     *my_o        = sh_buf + warp * HD;

#pragma unroll
	for (uint32_t g = 0u; g < MAX_GQ; g++) {
		if (g >= gqa_ratio)
			break;
#pragma unroll
		for (uint32_t j = 0u; j < E; j++) {
			const uint32_t d = v_is_contig ? (lane * E + j) : (j * 32u + lane);
			my_o[d]          = o_reg[g][j];
		}
		if (lane == 0u) {
			sh_m[warp] = m_sg[g];
			sh_l[warp] = l_sg[g];
		}
		__syncthreads();

		bool  have_m   = false;
		float m_global = -INFINITY;
		for (uint32_t k = 0u; k < n_warps; k++) {
			if (sh_l[k] > 0.0f) {
				m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
				have_m   = true;
			}
		}

		float l_global = 0.0f;
		float sg_scale[4];
		for (uint32_t k = 0u; k < 4u; k++) {
			if (k < n_warps && sh_l[k] > 0.0f) {
				const float w = exp2f(sh_m[k] - m_global);
				sg_scale[k]   = w;
				l_global += sh_l[k] * w;
			} else {
				sg_scale[k] = 0.0f;
			}
		}

		const uint64_t ml_idx = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
					 static_cast<uint64_t>(h0 + g)) * static_cast<uint64_t>(n_splits) +
					static_cast<uint64_t>(split);
		if (tid == 0u) {
			splitk_ml[ml_idx * 2ull]        = have_m ? (m_global * kLn2) : -INFINITY;
			splitk_ml[ml_idx * 2ull + 1ull] = l_global;
		}

		const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
		float      *o_dst = splitk_o + ml_idx * static_cast<uint64_t>(HD);
		for (uint32_t i = tid; i < HD; i += blockDim.x) {
			float acc = 0.0f;
			for (uint32_t k = 0u; k < n_warps; k++)
				acc = fmaf(sh_buf[k * HD + i], sg_scale[k], acc);
			o_dst[i] = acc * inv_l;
		}

		if (g + 1u < gqa_ratio)
			__syncthreads();
	}
}

template <uint32_t E, uint32_t MAX_GQ>
__device__ __forceinline__ void gqa_paged_splitk_gqa_dispatch_kv(const float    *q,
								 const uint8_t  *k_pool,
								 const uint8_t  *v_pool,
								 const uint32_t *slot_bt,
								 float          *splitk_o,
								 float          *splitk_ml,
								 float          *sh_buf,
								 float          *sh_m,
								 float          *sh_l,
								 uint32_t        kvh,
								 uint32_t        h0,
								 uint32_t        group_sz,
								 uint32_t        t,
								 uint32_t        split,
								 uint32_t        seq_len,
								 uint32_t        n_heads,
								 uint32_t        n_kv_heads,
								 uint32_t        b0,
								 uint32_t        b1,
								 uint32_t        min_pos,
								 uint32_t        sid,
								 uint32_t        ring_blocks,
								 uint32_t        kv_type_k,
								 uint32_t        kv_type_v,
								 uint32_t        k_row_bytes,
								 uint32_t        v_row_bytes,
								 uint32_t        n_splits,
								 float           scale,
								 float           attn_logit_softcap)
{
	if (kv_type_k == KV_TYPE_F16 && kv_type_v == KV_TYPE_F16) {
		gqa_paged_splitk_gqa_core<E, MAX_GQ, KV_TYPE_F16, KV_TYPE_F16>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	} else if (kv_type_k == KV_TYPE_Q8_0 && kv_type_v == KV_TYPE_Q8_0) {
		gqa_paged_splitk_gqa_core<E, MAX_GQ, KV_TYPE_Q8_0, KV_TYPE_Q8_0>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	} else if (kv_type_k == KV_TYPE_Q4_0 && kv_type_v == KV_TYPE_Q4_0) {
		gqa_paged_splitk_gqa_core<E, MAX_GQ, KV_TYPE_Q4_0, KV_TYPE_Q4_0>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	} else {
		gqa_paged_splitk_gqa_core<E, MAX_GQ, KV_TYPE_MIXED, KV_TYPE_MIXED>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	}
}

__device__ __forceinline__ void gqa_attention_paged_splitk_gqa_impl(const float    *q,
								    const uint8_t  *k_pool,
								    const uint8_t  *v_pool,
								    const uint32_t *block_tables,
								    float          *splitk_o,
								    float          *splitk_ml,
								    float          *sh_buf,
								    float          *sh_m,
								    float          *sh_l,
								    uint32_t        grp,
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
	if (n_kv_heads == 0u || (n_heads % n_kv_heads) != 0u)
		return;
	const uint32_t gqa_ratio = n_heads / n_kv_heads;
	const uint32_t group_sz  = gqa_group_size_dev(gqa_ratio);
	if (group_sz < 2u || group_sz > 4u)
		return;
	const uint32_t h0 = grp * group_sz;
	if (h0 + group_sz > n_heads)
		return;
	const uint32_t kvh = h0 / gqa_ratio;

	const uint32_t total_blks     = (seq_len + KV_BLOCK_SIZE - 1u) >> KV_BLOCK_SHIFT;
	const uint32_t min_pos        = swa_min_key_pos_seq(seq_len, sliding_window, swa_is_chunked);
	const uint32_t b_first        = min_pos >> KV_BLOCK_SHIFT;
	const uint32_t n_active       = total_blks - b_first;
	const uint32_t blks_per_split = (n_active + n_splits - 1u) / n_splits;
	const uint32_t b0             = b_first + split * blks_per_split;
	const uint32_t b1             = (b0 + blks_per_split < total_blks) ? (b0 + blks_per_split) : total_blks;

	if (b0 >= total_blks) {
		const uint32_t tid = threadIdx.x;
		if (tid < group_sz) {
			const uint32_t h      = h0 + tid;
			const uint64_t ml_idx = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
						 static_cast<uint64_t>(h)) * static_cast<uint64_t>(n_splits) +
						static_cast<uint64_t>(split);
			splitk_ml[ml_idx * 2ull]        = -INFINITY;
			splitk_ml[ml_idx * 2ull + 1ull] = 0.0f;
		}
		return;
	}

	const uint32_t *slot_bt = block_tables +
				  static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot);

	if (head_dim == 128u) {
		gqa_paged_splitk_gqa_dispatch_kv<4u, 4u>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	} else if (head_dim == 256u) {
		gqa_paged_splitk_gqa_dispatch_kv<8u, 4u>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	} else if (head_dim == 64u) {
		gqa_paged_splitk_gqa_dispatch_kv<2u, 4u>(
			q, k_pool, v_pool, slot_bt, splitk_o, splitk_ml, sh_buf, sh_m, sh_l,
			kvh, h0, group_sz, t, split, seq_len, n_heads, n_kv_heads, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap);
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_splitk_gqa(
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
	const uint32_t grp   = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (t >= n_items || n_splits == 0u || n_splits > 64u || split >= n_splits)
		return;

	extern __shared__ float sh_buf[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t sid     = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);

	gqa_attention_paged_splitk_gqa_impl(q, k_pool, v_pool, block_tables, splitk_o, splitk_ml,
					    sh_buf, sh_m, sh_l, grp, t, split, sid, seq_len,
					    n_heads, n_kv_heads, head_dim, max_blocks_per_slot,
					    kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					    n_splits, scale, attn_logit_softcap, sliding_window, ring_blocks,
					    swa_is_chunked);
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_splitk_gqa_ind(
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
	const uint32_t grp   = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (t >= n_items || n_splits == 0u || n_splits > 64u || split >= n_splits)
		return;

	extern __shared__ float sh_buf[];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	gqa_attention_paged_splitk_gqa_impl(q, k_pool, v_pool, block_tables, splitk_o, splitk_ml,
					    sh_buf, sh_m, sh_l, grp, t, split,
					    d_step_args[DECODE_STEP_ARG_SLOT],
					    d_step_args[DECODE_STEP_ARG_N_KV] + t, n_heads,
					    n_kv_heads, head_dim, max_blocks_per_slot, kv_type_k,
					    kv_type_v, k_row_bytes, v_row_bytes, n_splits, scale, attn_logit_softcap, sliding_window,
					    ring_blocks, swa_is_chunked);
}

extern "C" __global__ __launch_bounds__(128) void gqa_splitk_reduce(
	const float *splitk_o,
	const float *splitk_ml,
	const float *gate,
	float       *out,
	uint32_t     n_items,
	uint32_t     n_heads,
	uint32_t     head_dim,
	uint32_t     n_splits,
	uint32_t     has_output_gate,
	uint32_t     kv_type_v,
	const float *sinks,
	uint32_t     has_sinks)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 64u)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t lane    = tid & 31u;
	const uint32_t tg_size = blockDim.x;
	const uint32_t ns      = n_splits;

	__shared__ float sh_m[64];
	__shared__ float sh_l[64];
	__shared__ float sh_w[64];

	const uint64_t ml_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				  static_cast<uint64_t>(h)) * static_cast<uint64_t>(n_splits);

	if (tid < ns) {
		sh_m[tid] = splitk_ml[(ml_base + static_cast<uint64_t>(tid)) * 2ull];
		sh_l[tid] = splitk_ml[(ml_base + static_cast<uint64_t>(tid)) * 2ull + 1ull];
	}
	__syncthreads();

	if (tid == 0u) {
		bool  have_m   = false;
		float m_global = -INFINITY;
		for (uint32_t s = 0u; s < ns; s++) {
			if (sh_l[s] > 0.0f) {
				m_global = have_m ? fmaxf(m_global, sh_m[s]) : sh_m[s];
				have_m = true;
			}
		}
		float l_sum = 0.0f;
		for (uint32_t s = 0u; s < ns; s++) {
			if (sh_l[s] > 0.0f) {
				const float w = sh_l[s] * expf(sh_m[s] - m_global);
				sh_w[s] = w;
				l_sum += w;
			} else {
				sh_w[s] = 0.0f;
			}
		}
		if (has_sinks != 0u && have_m) {
			const float s_h   = sinks[h];
			const float m_new = fmaxf(m_global, s_h);
			const float alpha = expf(m_global - m_new);
			for (uint32_t s = 0u; s < ns; s++)
				sh_w[s] *= alpha;
			l_sum = l_sum * alpha + expf(s_h - m_new);
		}
		sh_l[0] = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
	}
	__syncthreads();

	const float inv_l = sh_l[0];
	const bool  rot_v = kv_type_is_rotated(kv_type_v) && ((head_dim & 31u) == 0u);
	const uint64_t q_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				 static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);

	for (uint32_t d = tid; d < head_dim; d += tg_size) {
		float acc = 0.0f;
		for (uint32_t s = 0u; s < ns; s++) {
			const float w = sh_w[s];
			if (w > 0.0f) {
				const uint64_t o_idx = (ml_base + static_cast<uint64_t>(s)) *
						       static_cast<uint64_t>(head_dim) +
						       static_cast<uint64_t>(d);
				acc = fmaf(splitk_o[o_idx], w, acc);
			}
		}
		float val = acc * inv_l;
		if (rot_v)
			val = kv_rht32_inverse_wave(val, lane);
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + d]);
		out[q_base + d] = val;
	}
}

#endif /* CINDER_HIP_GQA_SPLITK_HIP */
