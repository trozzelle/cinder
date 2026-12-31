/*
 * Cinder: kernels/hip/attn/hip_gqa_paged.hip
 *
 * Vectorized paged KV loaders and paged GQA block-range accumulators for HIP/CUDA.
 */
#ifndef CINDER_HIP_GQA_PAGED_HIP
#define CINDER_HIP_GQA_PAGED_HIP

#include "hip/core/hip_common.hip"

/* Vectorized paged KV row loaders for standard head dimensions (hd = 32 * E, E in {2, 4, 8}).
 * F16 maps lane l -> contiguous elements [l*E .. l*E + E - 1] via aligned 32/64/128-bit loads.
 * Q8_0 and Q4_0 map lane l -> strided elements j*32 + l with uniform 2-byte scale broadcast
 * and coalesced 32-lane byte loads across each 32-element group. */
static constexpr uint32_t KV_TYPE_MIXED = 0xFFu;

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_f16(const uint8_t *row, float dst[E], uint32_t lane);

template <>
__device__ __forceinline__ void kv_load_vec_f16<2u>(const uint8_t *row, float dst[2], uint32_t lane)
{
	const uint32_t w = reinterpret_cast<const uint32_t *>(row)[lane];
	dst[0] = f16_bits_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
	dst[1] = f16_bits_to_f32(static_cast<uint16_t>(w >> 16));
}

template <>
__device__ __forceinline__ void kv_load_vec_f16<4u>(const uint8_t *row, float dst[4], uint32_t lane)
{
	const uint2 w = reinterpret_cast<const uint2 *>(row)[lane];
	dst[0] = f16_bits_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
	dst[1] = f16_bits_to_f32(static_cast<uint16_t>(w.x >> 16));
	dst[2] = f16_bits_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
	dst[3] = f16_bits_to_f32(static_cast<uint16_t>(w.y >> 16));
}

template <>
__device__ __forceinline__ void kv_load_vec_f16<8u>(const uint8_t *row, float dst[8], uint32_t lane)
{
	const uint4 w = reinterpret_cast<const uint4 *>(row)[lane];
	dst[0] = f16_bits_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
	dst[1] = f16_bits_to_f32(static_cast<uint16_t>(w.x >> 16));
	dst[2] = f16_bits_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
	dst[3] = f16_bits_to_f32(static_cast<uint16_t>(w.y >> 16));
	dst[4] = f16_bits_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
	dst[5] = f16_bits_to_f32(static_cast<uint16_t>(w.z >> 16));
	dst[6] = f16_bits_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
	dst[7] = f16_bits_to_f32(static_cast<uint16_t>(w.w >> 16));
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_q8(const uint8_t *row, float dst[E], uint32_t lane)
{
#pragma unroll
	for (uint32_t g = 0u; g < E; g++) {
		const uint8_t *blk = row + static_cast<uint64_t>(g) * 34ull;
		const float    sc  = f16_bits_to_f32(*reinterpret_cast<const uint16_t *>(blk));
		const int32_t  q   = static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane]));
		dst[g]             = sc * static_cast<float>(q);
	}
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_q4(const uint8_t *row, float dst[E], uint32_t lane)
{
	const uint32_t byte_idx = 2u + (lane & 15u);
	const bool     hi       = (lane >= 16u);
#pragma unroll
	for (uint32_t g = 0u; g < E; g++) {
		const uint8_t *blk = row + static_cast<uint64_t>(g) * 18ull;
		const float    sc  = f16_bits_to_f32(*reinterpret_cast<const uint16_t *>(blk));
		const uint8_t  b   = blk[byte_idx];
		const uint32_t nib = hi ? (b >> 4) : (b & 0x0Fu);
		dst[g]             = sc * static_cast<float>(static_cast<int32_t>(nib) - 8);
	}
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_bf16(const uint8_t *row, float dst[E], uint32_t lane);

template <>
__device__ __forceinline__ void kv_load_vec_bf16<2u>(const uint8_t *row, float dst[2], uint32_t lane)
{
	const uint32_t w = reinterpret_cast<const uint32_t *>(row)[lane];
	dst[0] = bf16_bits_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
	dst[1] = bf16_bits_to_f32(static_cast<uint16_t>(w >> 16));
}

template <>
__device__ __forceinline__ void kv_load_vec_bf16<4u>(const uint8_t *row, float dst[4], uint32_t lane)
{
	const uint2 w = reinterpret_cast<const uint2 *>(row)[lane];
	dst[0] = bf16_bits_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
	dst[1] = bf16_bits_to_f32(static_cast<uint16_t>(w.x >> 16));
	dst[2] = bf16_bits_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
	dst[3] = bf16_bits_to_f32(static_cast<uint16_t>(w.y >> 16));
}

template <>
__device__ __forceinline__ void kv_load_vec_bf16<8u>(const uint8_t *row, float dst[8], uint32_t lane)
{
	const uint4 w = reinterpret_cast<const uint4 *>(row)[lane];
	dst[0] = bf16_bits_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
	dst[1] = bf16_bits_to_f32(static_cast<uint16_t>(w.x >> 16));
	dst[2] = bf16_bits_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
	dst[3] = bf16_bits_to_f32(static_cast<uint16_t>(w.y >> 16));
	dst[4] = bf16_bits_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
	dst[5] = bf16_bits_to_f32(static_cast<uint16_t>(w.z >> 16));
	dst[6] = bf16_bits_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
	dst[7] = bf16_bits_to_f32(static_cast<uint16_t>(w.w >> 16));
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_f8(const uint8_t *row, float dst[E], uint32_t lane);

template <>
__device__ __forceinline__ void kv_load_vec_f8<2u>(const uint8_t *row, float dst[2], uint32_t lane)
{
	const uint16_t w = reinterpret_cast<const uint16_t *>(row)[lane];
	dst[0] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w & 0xFFu));
	dst[1] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w >> 8));
}

template <>
__device__ __forceinline__ void kv_load_vec_f8<4u>(const uint8_t *row, float dst[4], uint32_t lane)
{
	const uint32_t w = reinterpret_cast<const uint32_t *>(row)[lane];
	dst[0] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w & 0xFFu));
	dst[1] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w >> 8) & 0xFFu));
	dst[2] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w >> 16) & 0xFFu));
	dst[3] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w >> 24));
}

template <>
__device__ __forceinline__ void kv_load_vec_f8<8u>(const uint8_t *row, float dst[8], uint32_t lane)
{
	const uint2 w = reinterpret_cast<const uint2 *>(row)[lane];
	dst[0] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w.x & 0xFFu));
	dst[1] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w.x >> 8) & 0xFFu));
	dst[2] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w.x >> 16) & 0xFFu));
	dst[3] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w.x >> 24));
	dst[4] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w.y & 0xFFu));
	dst[5] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w.y >> 8) & 0xFFu));
	dst[6] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((w.y >> 16) & 0xFFu));
	dst[7] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(w.y >> 24));
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_tq4(const uint8_t *row, float dst[E], uint32_t lane)
{
	const uint32_t byte_idx = 2u + (lane & 15u);
	const bool     hi       = (lane >= 16u);
#pragma unroll
	for (uint32_t g = 0u; g < E; g++) {
		const uint8_t *blk = row + static_cast<uint64_t>(g) * 18ull;
		const float    sc  = f16_bits_to_f32(*reinterpret_cast<const uint16_t *>(blk));
		const uint8_t  b   = blk[byte_idx];
		const uint32_t nib = hi ? (b >> 4) : (b & 0x0Fu);
		dst[g]             = sc * kv_tq4_centroid(nib);
	}
}

template <uint32_t E>
__device__ __forceinline__ void kv_load_vec_tq3(const uint8_t *row, float dst[E], uint32_t lane)
{
	const uint32_t bit    = lane * 3u;
	const uint32_t bi     = bit >> 3;
	const uint32_t sh     = bit & 7u;
	const bool     has_hi = (bi + 1u < 12u);
#pragma unroll
	for (uint32_t g = 0u; g < E; g++) {
		const uint8_t *blk  = row + static_cast<uint64_t>(g) * 14ull;
		const float    sc   = f16_bits_to_f32(*reinterpret_cast<const uint16_t *>(blk));
		const uint8_t *qs   = blk + 2u;
		const uint32_t pair = static_cast<uint32_t>(qs[bi]) |
				      (has_hi ? (static_cast<uint32_t>(qs[bi + 1u]) << 8) : 0u);
		dst[g]              = sc * kv_tq3_centroid((pair >> sh) & 7u);
	}
}

template <uint32_t E, uint32_t KV_T>
__device__ __forceinline__ void kv_load_vec_t(uint32_t rt_kv_type, const uint8_t *row, float dst[E], uint32_t lane)
{
	if constexpr (KV_T == KV_TYPE_F16) {
		(void)rt_kv_type;
		kv_load_vec_f16<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_BF16) {
		(void)rt_kv_type;
		kv_load_vec_bf16<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_F8_E4M3) {
		(void)rt_kv_type;
		kv_load_vec_f8<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_Q8_0) {
		(void)rt_kv_type;
		kv_load_vec_q8<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_Q4_0) {
		(void)rt_kv_type;
		kv_load_vec_q4<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_TQ4) {
		(void)rt_kv_type;
		kv_load_vec_tq4<E>(row, dst, lane);
	} else if constexpr (KV_T == KV_TYPE_TQ3) {
		(void)rt_kv_type;
		kv_load_vec_tq3<E>(row, dst, lane);
	} else {
		if (rt_kv_type == KV_TYPE_F16) {
			kv_load_vec_f16<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_BF16) {
			kv_load_vec_bf16<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_F8_E4M3) {
			kv_load_vec_f8<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_Q8_0) {
			kv_load_vec_q8<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_Q4_0) {
			kv_load_vec_q4<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_TQ4) {
			kv_load_vec_tq4<E>(row, dst, lane);
		} else if (rt_kv_type == KV_TYPE_TQ3) {
			kv_load_vec_tq3<E>(row, dst, lane);
		} else {
#pragma unroll
			for (uint32_t j = 0u; j < E; j++)
				dst[j] = 0.0f;
		}
	}
}

template <uint32_t E>
__device__ __forceinline__ void q_load_vec(const float *qh, float dst[E], uint32_t kv_type_k, float sc, uint32_t lane)
{
	if (!kv_type_uses_group32(kv_type_k)) {
		if constexpr (E == 2u) {
			const float2 v = reinterpret_cast<const float2 *>(qh)[lane];
			dst[0] = v.x * sc;
			dst[1] = v.y * sc;
		} else if constexpr (E == 4u) {
			const float4 v = reinterpret_cast<const float4 *>(qh)[lane];
			dst[0] = v.x * sc;
			dst[1] = v.y * sc;
			dst[2] = v.z * sc;
			dst[3] = v.w * sc;
		} else {
			const float4 v0 = reinterpret_cast<const float4 *>(qh)[lane * 2u];
			const float4 v1 = reinterpret_cast<const float4 *>(qh)[lane * 2u + 1u];
			dst[0] = v0.x * sc;
			dst[1] = v0.y * sc;
			dst[2] = v0.z * sc;
			dst[3] = v0.w * sc;
			dst[4] = v1.x * sc;
			dst[5] = v1.y * sc;
			dst[6] = v1.z * sc;
			dst[7] = v1.w * sc;
		}
	} else {
		const bool rot = kv_type_is_rotated(kv_type_k);
#pragma unroll
		for (uint32_t j = 0u; j < E; j++) {
			float v = qh[j * 32u + lane] * sc;
			if (rot)
				v = kv_rht32_forward_wave(v, lane);
			dst[j] = v;
		}
	}
}

template <uint32_t E, uint32_t KV_K, uint32_t KV_V>
__device__ __forceinline__ void gqa_paged_block_range_vec(const float    *qh,
							  const uint8_t  *k_pool,
							  const uint8_t  *v_pool,
							  const uint32_t *slot_bt,
							  float          *sh_o,
							  float          *sh_m,
							  float          *sh_l,
							  uint32_t        kvh,
							  uint32_t        n_kv_heads,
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
	constexpr uint32_t HD     = 32u * E;
	constexpr float    kLog2E = 1.4426950408889634f;
	constexpr float    kLn2   = 0.6931471805599453f;

	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	float q_reg[E];
	float o_reg[E];
	q_load_vec<E>(qh, q_reg, kv_type_k, scale * kLog2E, lane);
#pragma unroll
	for (uint32_t j = 0u; j < E; j++)
		o_reg[j] = 0.0f;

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

			float kv[E];
			kv_load_vec_t<E, KV_K>(kv_type_k, ks, kv, lane);

			float dot = 0.0f;
#pragma unroll
			for (uint32_t j = 0u; j < E; j++)
				dot = fmaf(q_reg[j], kv[j], dot);
			float sc = warp_sum_32(dot);
			if (attn_logit_softcap > 0.0f)
				sc = (attn_logit_softcap * kLog2E) * tanhf((sc * kLn2) / attn_logit_softcap);

			const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? exp2f(m_sg - m_new) : 0.0f;
			const float w     = exp2f(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			kv_load_vec_t<E, KV_V>(kv_type_v, vs, kv, lane);
#pragma unroll
			for (uint32_t j = 0u; j < E; j++)
				o_reg[j] = fmaf(w, kv[j], o_reg[j] * alpha);
		}
	}

	const bool v_is_contig = !kv_type_uses_group32((KV_V == KV_TYPE_MIXED) ? kv_type_v : KV_V);
	float     *my_o        = sh_o + warp * HD;
#pragma unroll
	for (uint32_t j = 0u; j < E; j++) {
		const uint32_t d = v_is_contig ? (lane * E + j) : (j * 32u + lane);
		my_o[d]          = o_reg[j];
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
			have_m   = true;
		}
	}

	float l_global = 0.0f;
	for (uint32_t k = 0u; k < 4u; k++) {
		if (k < n_warps && sh_l[k] > 0.0f) {
			const float w   = exp2f(sh_m[k] - m_global);
			sg_scale_out[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale_out[k] = 0.0f;
		}
	}

	have_m_out   = have_m;
	m_global_out = have_m ? (m_global * kLn2) : -INFINITY;
	l_global_out = l_global;
}

template <uint32_t E>
__device__ __forceinline__ void gqa_paged_block_range_vec_dispatch(const float    *qh,
								   const uint8_t  *k_pool,
								   const uint8_t  *v_pool,
								   const uint32_t *slot_bt,
								   float          *sh_o,
								   float          *sh_m,
								   float          *sh_l,
								   uint32_t        kvh,
								   uint32_t        n_kv_heads,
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
	if (kv_type_k == KV_TYPE_F16 && kv_type_v == KV_TYPE_F16) {
		gqa_paged_block_range_vec<E, KV_TYPE_F16, KV_TYPE_F16>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_BF16 && kv_type_v == KV_TYPE_BF16) {
		gqa_paged_block_range_vec<E, KV_TYPE_BF16, KV_TYPE_BF16>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_F8_E4M3 && kv_type_v == KV_TYPE_F8_E4M3) {
		gqa_paged_block_range_vec<E, KV_TYPE_F8_E4M3, KV_TYPE_F8_E4M3>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_Q8_0 && kv_type_v == KV_TYPE_Q8_0) {
		gqa_paged_block_range_vec<E, KV_TYPE_Q8_0, KV_TYPE_Q8_0>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_Q4_0 && kv_type_v == KV_TYPE_Q4_0) {
		gqa_paged_block_range_vec<E, KV_TYPE_Q4_0, KV_TYPE_Q4_0>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_TQ4 && kv_type_v == KV_TYPE_TQ4) {
		gqa_paged_block_range_vec<E, KV_TYPE_TQ4, KV_TYPE_TQ4>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else if (kv_type_k == KV_TYPE_TQ3 && kv_type_v == KV_TYPE_TQ3) {
		gqa_paged_block_range_vec<E, KV_TYPE_TQ3, KV_TYPE_TQ3>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	} else {
		gqa_paged_block_range_vec<E, KV_TYPE_MIXED, KV_TYPE_MIXED>(
			qh, k_pool, v_pool, slot_bt, sh_o, sh_m, sh_l, kvh, n_kv_heads, seq_len, b0, b1, min_pos, sid, ring_blocks,
			kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, scale, attn_logit_softcap, have_m_out, m_global_out,
			l_global_out, sg_scale_out);
	}
}

#endif /* CINDER_HIP_GQA_PAGED_HIP */
