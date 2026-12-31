/*
 * Cinder: kernels/hip/attn/hip_gqa_attn.hip
 *
 * Causal GQA over FP16 KV cache and paged KV cache write kernels for HIP/CUDA.
 */
#ifndef CINDER_HIP_GQA_ATTN_HIP
#define CINDER_HIP_GQA_ATTN_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 5. gqa_attention: causal GQA over FP16 KV cache + optional sigmoid(gate)   */
/*    Grid: (n_heads, n_tokens, 1), Block: (128, 1, 1) (4 wave32 warps)       */
/*    Dynamic shared memory: 4 * head_dim * sizeof(float)                     */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void gqa_attention_head(const float    *q,
						   const uint16_t *k_cache_slot,
						   const uint16_t *v_cache_slot,
						   const float    *gate,
						   float          *out,
						   float          *sh_o,
						   float          *sh_m,
						   float          *sh_l,
						   uint32_t        h,
						   uint32_t        t,
						   uint32_t        seq_len,
						   uint32_t        n_heads,
						   uint32_t        n_kv_heads,
						   uint32_t        head_dim,
						   uint32_t        has_output_gate,
						   float           scale)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	const uint32_t hd        = head_dim;
	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
	const uint64_t kv_stride = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(hd);
	const uint64_t kvh_off   = static_cast<uint64_t>(kvh) * static_cast<uint64_t>(hd);
	const float   *qh        = q + q_base;

	float *my_o = sh_o + warp * hd;
	for (uint32_t i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	for (uint32_t s = warp; s < seq_len; s += n_warps) {
		const uint16_t *ks = k_cache_slot + static_cast<uint64_t>(s) * kv_stride + kvh_off;
		const uint16_t *vs = v_cache_slot + static_cast<uint64_t>(s) * kv_stride + kvh_off;

		float dot = 0.0f;
		for (uint32_t i = lane; i < hd; i += 32u)
			dot = fmaf(qh[i], f16_bits_to_f32(ks[i]), dot);
		const float sc = wave32_sum_all(dot) * scale;

		const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
		const float w     = expf(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint32_t i = lane; i < hd; i += 32u)
			my_o[i] = fmaf(w, f16_bits_to_f32(vs[i]), my_o[i] * alpha);
	}

	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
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

	for (uint32_t i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc = fmaf(sh_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention(const float    *q,
					 const uint16_t *k_cache,
					 const uint16_t *v_cache,
					 const float    *gate,
					 float          *out,
					 uint32_t        n_tokens,
					 uint32_t        n_heads,
					 uint32_t        n_kv_heads,
					 uint32_t        head_dim,
					 uint32_t        pos,
					 uint32_t        has_output_gate,
					 float           scale)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_tokens)
		return;

	extern __shared__ float sh_o[];
	__shared__ float sh_m[8];
	__shared__ float sh_l[8];

	gqa_attention_head(q, k_cache, v_cache, gate, out, sh_o, sh_m, sh_l,
			   h, t, pos + t + 1u, n_heads, n_kv_heads, head_dim,
			   has_output_gate, scale);
}

/* -------------------------------------------------------------------------- */
/* 5b. Stage 2b.4 Paged KV Write, Paged GQA & Adaptive Split-K FlashDecoding  */
/* -------------------------------------------------------------------------- */
__device__ __forceinline__ void kv_store_scalar_elem(uint32_t kv_type,
						      uint8_t *row,
						      uint32_t d,
						      float    v)
{
	if (kv_type == KV_TYPE_F16) {
		write_u16_le(row + static_cast<uint64_t>(d) * 2ull, f32_to_f16_bits(v));
		return;
	}
	if (kv_type == KV_TYPE_BF16) {
		write_u16_le(row + static_cast<uint64_t>(d) * 2ull, f32_to_bf16_bits(v));
		return;
	}
	if (kv_type == KV_TYPE_F8_E4M3)
		row[d] = kv_f32_to_fp8_e4m3fn(v);
}

__device__ __forceinline__ void kv_cache_write_paged_impl(
	const float    *k_in,
	const float    *v_in,
	uint8_t        *k_pool,
	uint8_t        *v_pool,
	const uint32_t *block_tables,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_tokens,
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
	uint32_t        use_group32,
	uint32_t        ring_blocks)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
			     static_cast<uint64_t>(threadIdx.x);

	if (use_group32 != 0u) {
		const uint32_t n_groups = head_dim >> 5;
		const uint64_t stride_g = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(n_groups);
		const uint64_t total    = static_cast<uint64_t>(n_tokens) * stride_g;
		if (gid >= total)
			return;

		const uint32_t tok = static_cast<uint32_t>(gid / stride_g);
		const uint32_t rem = static_cast<uint32_t>(gid % stride_g);
		const uint32_t kvh = rem / n_groups;
		const uint32_t grp = rem % n_groups;

		const uint32_t sid  = (is_batched != 0u) ? slot_ids[tok] : slot_id;
		const uint32_t pos  = (is_batched != 0u) ? positions[tok] : (pos_base + tok);
		const uint32_t blk  = pos >> KV_BLOCK_SHIFT;
		const uint32_t phys = (ring_blocks > 0u)
					      ? (sid * ring_blocks + (blk % ring_blocks))
					      : block_tables[static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot) + blk];
		const uint32_t off_in_blk = pos & (KV_BLOCK_SIZE - 1u);

		const uint64_t src_off = (static_cast<uint64_t>(tok) * static_cast<uint64_t>(n_kv_heads) +
					  static_cast<uint64_t>(kvh)) * static_cast<uint64_t>(head_dim) +
					 static_cast<uint64_t>(grp) * 32ull;
		const uint64_t k_grp_bytes = static_cast<uint64_t>(kv_group_bytes(kv_type_k));
		const uint64_t v_grp_bytes = static_cast<uint64_t>(kv_group_bytes(kv_type_v));
		const uint64_t k_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes) +
				       static_cast<uint64_t>(grp) * k_grp_bytes;
		const uint64_t v_dst = kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes) +
				       static_cast<uint64_t>(grp) * v_grp_bytes;

		kv_pack_group32(kv_type_k, k_in + src_off, k_pool + k_dst);
		kv_pack_group32(kv_type_v, v_in + src_off, v_pool + v_dst);
		return;
	}

	/* Element-per-thread path for non-group32 formats (F16, BF16, F8_E4M3) */
	const uint64_t stride = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(head_dim);
	const uint64_t total  = static_cast<uint64_t>(n_tokens) * stride;
	if (gid >= total)
		return;

	const uint32_t tok = static_cast<uint32_t>(gid / stride);
	const uint32_t rem = static_cast<uint32_t>(gid % stride);
	const uint32_t kvh = rem / head_dim;
	const uint32_t d   = rem % head_dim;

	const uint32_t sid  = (is_batched != 0u) ? slot_ids[tok] : slot_id;
	const uint32_t pos  = (is_batched != 0u) ? positions[tok] : (pos_base + tok);
	const uint32_t blk  = pos >> KV_BLOCK_SHIFT;
	const uint32_t phys = (ring_blocks > 0u)
				      ? (sid * ring_blocks + (blk % ring_blocks))
				      : block_tables[static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot) + blk];
	const uint32_t off_in_blk = pos & (KV_BLOCK_SIZE - 1u);

	uint8_t *k_row = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
	uint8_t *v_row = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);
	kv_store_scalar_elem(kv_type_k, k_row, d, k_in[gid]);
	kv_store_scalar_elem(kv_type_v, v_row, d, v_in[gid]);
}

extern "C" __global__ __launch_bounds__(256) void kv_cache_write_paged(
	const float    *k_in,
	const float    *v_in,
	uint8_t        *k_pool,
	uint8_t        *v_pool,
	const uint32_t *block_tables,
	const uint32_t *slot_ids,
	const uint32_t *positions,
	uint32_t        n_tokens,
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
	uint32_t        use_group32,
	uint32_t        ring_blocks)
{
	kv_cache_write_paged_impl(k_in, v_in, k_pool, v_pool, block_tables, slot_ids, positions, n_tokens,
				  n_kv_heads, head_dim, slot_id, pos_base, max_blocks_per_slot, kv_type_k,
				  kv_type_v, k_row_bytes, v_row_bytes, is_batched, use_group32, ring_blocks);
}

/* kv_cache_write_paged_ind: kv_cache_write_paged for a HIP Graph decode replay. The slot and the first
 * position come from d_step_args[DECODE_STEP_ARG_SLOT / DECODE_STEP_ARG_POS]; token t of the chunk lands
 * at position pos + t of that slot (single sequence, never batched). */
extern "C" __global__ __launch_bounds__(256) void kv_cache_write_paged_ind(
	const float    *k_in,
	const float    *v_in,
	uint8_t        *k_pool,
	uint8_t        *v_pool,
	const uint32_t *block_tables,
	const uint32_t *d_step_args,
	uint32_t        n_tokens,
	uint32_t        n_kv_heads,
	uint32_t        head_dim,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        use_group32,
	uint32_t        ring_blocks)
{
	kv_cache_write_paged_impl(k_in, v_in, k_pool, v_pool, block_tables, nullptr, nullptr, n_tokens,
				  n_kv_heads, head_dim, d_step_args[DECODE_STEP_ARG_SLOT],
				  d_step_args[DECODE_STEP_ARG_POS], max_blocks_per_slot, kv_type_k, kv_type_v,
				  k_row_bytes, v_row_bytes, 0u, use_group32, ring_blocks);
}

#endif /* CINDER_HIP_GQA_ATTN_HIP */
