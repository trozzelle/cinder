/*
 * Cinder: engine/kernels/metal4_flash_attn.metal
 *
 * Metal 4 (-std=metal4.0, Apple10 / M5 Neural Accelerators) tiled paged FlashAttention
 * prefill kernels — single-pass and 2-pass Split-K:
 *
 *   gqa_attention_paged_flash_mpp_d{64,128,256}            (single-pass, Br = 32, Bc = 32)
 *   gqa_attention_paged_flash_mpp_br64_d{64,128}           (single-pass, Br = 64, Bc = 32)
 *   gqa_attention_paged_flash_mpp_splitk_d{64,128,256}     (Split-K Pass 1, Br = 32, Bc = 32)
 *
 * Drop-in companion to engine/kernels/metal_flash_attn.metal with full feature parity across
 * all 7 KV cache types (F16, BF16, FP8, Q8_0, Q4_0, rotated TQ4/TQ3), SWA & chunked SWA ring
 * blocks, attn_logit_softcap, learned attention sinks, and output gating.
 *
 * Key wins over Metal 3.1 simdgroup_matrix:
 *   1. Uses mpp::tensor_ops::matmul2d on Apple10 Neural Accelerators for both S = Q @ K^T
 *      and O += P @ V (FP16 inputs, FP32 accumulation).
 *   2. Register-resident O rescaling via cooperative_tensor<float> (is_valid_element /
 *      get_multidimensional_index), eliminating sh_o_fix threadgroup spills and barriers.
 *   3. Uniform Bc = 32 (2 physical 16-token KV blocks per outer step), halving online-softmax
 *      iterations and aligning Bc = 32 1:1 with the 32-lane simdgroup width.
 *   4. Static threadgroup memory <= 32 KiB via sh_S/sh_KV aliasing (and D_tile = 128 sub-tiling
 *      at D = 256). Split-K Pass 1 writes normalized O_s / l_s + (m_s, l_s) directly into
 *      gqa_splitk_reduce's layout so Pass 2 reuses metal_ops.metallib's gqa_splitk_reduce.
 *
 * Must be #included by metal4_ops.metal after metal_params.h, metal_common.metal, and
 * metal4_mpp.metal (ADR 0002 Invariant 6). Internal symbols are prefixed FA4_ / flash_attn_mpp_ /
 * FlashAttnMpp.
 */
#ifndef CINDER_ENGINE_METAL4_FLASH_ATTN_METAL
#define CINDER_ENGINE_METAL4_FLASH_ATTN_METAL

constant uint FA4_BC      = 32u;  /* 2 physical paged KV blocks == simdgroup width */
constant uint FA4_NSG     = 4u;   /* simdgroups per threadgroup */
constant uint FA4_THREADS = 128u; /* FA4_NSG * 32 */

static_assert(FA4_BC == 2u * KV_BLOCK_SIZE,
	      "metal4_flash_attn Bc must be exactly two paged KV blocks");

template <uint D, uint BR, uint D_TILE>
struct FlashAttnMppTg {
	union {
		half  sh_Q[BR * D];
		float sh_O_rot[BR * 32u];
	};
	union {
		half  sh_KV[FA4_BC * D_TILE];
		float sh_S[BR * FA4_BC];
	};
	half  sh_P[BR * FA4_BC];
	float sh_m[BR];
	float sh_l[BR];
	float sh_alpha[BR];
	float sh_inv_l[BR];
	uint  sh_grew[FA4_NSG];
};

static_assert(sizeof(FlashAttnMppTg<64u, 32u, 64u>) <= 32768u &&
	      sizeof(FlashAttnMppTg<64u, 64u, 64u>) <= 32768u &&
	      sizeof(FlashAttnMppTg<128u, 32u, 128u>) <= 32768u &&
	      sizeof(FlashAttnMppTg<128u, 64u, 128u>) <= 32768u &&
	      sizeof(FlashAttnMppTg<256u, 32u, 128u>) <= 32768u,
	      "metal4_flash_attn threadgroup working set must fit in 32 KiB");

inline float flash_attn_mpp_inv_l(float m_old, float l_old, bool has_sink, float sink_val)
{
	if (l_old <= 0.0f)
		return 0.0f;
	if (!has_sink)
		return 1.0f / l_old;
	const float m_new = max(m_old, sink_val);
	const float alpha = exp(m_old - m_new);
	const float l_new = l_old * alpha + exp(sink_val - m_new);
	return (l_new > 0.0f) ? (alpha / l_new) : 0.0f;
}

/*
 * Stage Q[q0 .. q0 + BR, h, 0 .. D) into sh_Q as dense [BR, D_TILE] slice(s):
 * for D == D_TILE (64, 128), one contiguous [BR, D] tile; for D == 256 (D_TILE == 128),
 * slice 0 [BR, 128] at offset 0 and slice 1 [BR, 128] at offset BR * 128 so each slice
 * wraps directly as tensor_inline<extents<int32_t, D_TILE, BR>>.
 */
template <uint D, uint BR, uint D_TILE>
inline void flash_attn_mpp_stage_q(threadgroup half        *sh_Q,
				   device const float      *q,
				   uint                     q0,
				   ulong                    q_row_stride,
				   ulong                    head_off,
				   uint                     n_items,
				   uint                     kv_type_k,
				   uint                     tid,
				   uint                     sg,
				   uint                     lane)
{
	if (kv_type_is_rotated(kv_type_k)) {
		constexpr uint N_GRP        = D / 32u;
		constexpr uint TOTAL_CHUNKS = BR * N_GRP;
		for (uint chunk = sg; chunk < TOTAL_CHUNKS; chunk += FA4_NSG) {
			const uint r = chunk / N_GRP;
			const uint g = chunk % N_GRP;
			const uint d = g * 32u + lane;
			float v = 0.0f;
			if (q0 + r < n_items)
				v = q[ulong(q0 + r) * q_row_stride + head_off + ulong(d)];
			v = kv_rht32_forward_wave(v, lane);
			const uint slice  = d / D_TILE;
			const uint d_loc  = d % D_TILE;
			sh_Q[slice * (BR * D_TILE) + r * D_TILE + d_loc] = half(v);
		}
	} else {
		constexpr uint VECS_PER_ROW = D / 4u;
		constexpr uint TOTAL_VECS   = (BR * D) / 4u;
		constexpr uint ITERS        = TOTAL_VECS / FA4_THREADS;
		device const float4 *q4     = (device const float4 *)q;
		threadgroup half4   *sh_q4  = (threadgroup half4 *)sh_Q;
		const ulong q4_row_stride   = q_row_stride >> 2;
		const ulong head_off4       = head_off >> 2;
		constexpr uint D_TILE4      = D_TILE / 4u;
		#pragma unroll
		for (uint i = 0u; i < ITERS; i++) {
			const uint vidx = tid + i * FA4_THREADS;
			const uint r    = vidx / VECS_PER_ROW;
			const uint dv   = vidx % VECS_PER_ROW;
			half4 hv        = half4(0.0h);
			if (q0 + r < n_items)
				hv = half4(q4[ulong(q0 + r) * q4_row_stride + head_off4 + ulong(dv)]);
			const uint slice = dv / D_TILE4;
			const uint d_loc = dv % D_TILE4;
			sh_q4[slice * (BR * D_TILE4) + r * D_TILE4 + d_loc] = hv;
		}
	}
}

/*
 * Stage 2 physical paged KV blocks (b0, b1 = b0 + 1) for columns [d_off, d_off + D_TILE)
 * into sh_KV[32, D_TILE] as half. Positions beyond q_max, before tile_min_pos, or from an
 * out-of-range second block (b0 + 1 >= blk_end) are zero-filled to prevent NaN poisoning.
 */
template <uint D_TILE>
inline void flash_attn_mpp_stage_kv_pair(threadgroup half   *sh_KV,
					 device const uchar *pool,
					 uint                phys0,
					 uint                phys1,
					 bool                has_b1,
					 uint                kvh,
					 uint                kv_start,
					 uint                tile_min_pos,
					 uint                q_max,
					 uint                n_kv_heads,
					 uint                row_bytes,
					 uint                kv_type,
					 uint                d_off,
					 uint                tid)
{
	const bool full_valid = has_b1 && (kv_start >= tile_min_pos) &&
				(kv_start + (FA4_BC - 1u) <= q_max);
	if (kv_type == KV_TYPE_F16) {
		constexpr uint D_TILE4   = D_TILE / 4u;
		constexpr uint ITERS     = (FA4_BC * D_TILE4) / FA4_THREADS;
		const ulong    blk0_base = kv_pool_row_offset(phys0, kvh, 0u, n_kv_heads, row_bytes) +
					   ulong(d_off) * sizeof(half);
		const ulong    blk1_base = has_b1
						   ? (kv_pool_row_offset(phys1, kvh, 0u, n_kv_heads, row_bytes) +
						      ulong(d_off) * sizeof(half))
						   : 0ul;
		threadgroup half4 *sh_kv4 = (threadgroup half4 *)sh_KV;
		if (full_valid) {
			#pragma unroll
			for (uint i = 0u; i < ITERS; i++) {
				const uint vidx   = tid + i * FA4_THREADS;
				const uint j      = vidx / D_TILE4;
				const uint dc4    = vidx % D_TILE4;
				const ulong base  = (j < KV_BLOCK_SIZE) ? blk0_base : blk1_base;
				const uint  j_in  = j & (KV_BLOCK_SIZE - 1u);
				device const half4 *src =
					(device const half4 *)(pool + base + ulong(j_in) * ulong(row_bytes));
				sh_kv4[vidx] = src[dc4];
			}
		} else {
			#pragma unroll
			for (uint i = 0u; i < ITERS; i++) {
				const uint vidx   = tid + i * FA4_THREADS;
				const uint j      = vidx / D_TILE4;
				const uint dc4    = vidx % D_TILE4;
				const bool second = (j >= KV_BLOCK_SIZE);
				const uint kv_pos = kv_start + j;
				half4 hv          = half4(0.0h);
				if ((!second || has_b1) && kv_pos >= tile_min_pos && kv_pos <= q_max) {
					const ulong base = second ? blk1_base : blk0_base;
					const uint  j_in = j & (KV_BLOCK_SIZE - 1u);
					device const half4 *src =
						(device const half4 *)(pool + base + ulong(j_in) * ulong(row_bytes));
					hv = src[dc4];
				}
				sh_kv4[vidx] = hv;
			}
		}
		return;
	}

	constexpr uint ELEMS = (FA4_BC * D_TILE) / FA4_THREADS;
	#pragma unroll
	for (uint i = 0u; i < ELEMS; i++) {
		const uint idx    = tid + i * FA4_THREADS;
		const uint j      = idx / D_TILE;
		const uint dc     = idx % D_TILE;
		const bool second = (j >= KV_BLOCK_SIZE);
		const uint kv_pos = kv_start + j;
		float v = 0.0f;
		if (full_valid || ((!second || has_b1) && kv_pos >= tile_min_pos && kv_pos <= q_max)) {
			const uint phys = second ? phys1 : phys0;
			const uint j_in = j & (KV_BLOCK_SIZE - 1u);
			device const uchar *row =
				pool + kv_pool_row_offset(phys, kvh, j_in, n_kv_heads, row_bytes);
			v = kv_load_elem(kv_type, row, d_off + dc);
			if (kv_type == KV_TYPE_BF16)
				v = clamp(v, -65504.0f, 65504.0f);
		}
		sh_KV[j * D_TILE + dc] = half(v);
	}
}

template <typename CoopT>
inline void flash_attn_mpp_zero_coop(thread CoopT &c)
{
	#pragma unroll
	for (uint16_t i = 0; i < c.get_capacity(); ++i) {
		if (c.is_valid_element(i))
			c[i] = 0.0f;
	}
}

template <typename CoopT>
inline void flash_attn_mpp_rescale_coop(thread CoopT &c, threadgroup const float *sh_alpha)
{
	#pragma unroll
	for (uint16_t i = 0; i < c.get_capacity(); ++i) {
		if (c.is_valid_element(i)) {
			const uint r = uint(c.get_multidimensional_index(i)[1]);
			c[i] *= sh_alpha[r];
		}
	}
}

template <uint D, uint BR, uint D_TILE, bool IS_SPLITK>
inline void flash_attn_mpp_core(device const float                     *q,
				device const uchar                     *k_pool,
				device const uchar                     *v_pool,
				device const float                     *gate,
				device float                           *out,
				device const uint                      *block_tables,
				device float2                          *ml_partial,
				constant AttnPagedParams               &p,
				device const float                     *sinks,
				device const uint                      *bidir_max_k,
				threadgroup FlashAttnMppTg<D, BR, D_TILE> &tg,
				uint3                                   tgid,
				uint                                    tid,
				uint                                    sg,
				uint                                    lane)
{
	static_assert(D == 64u || D == 128u || D == 256u,
		      "metal4_flash_attn supports head_dim 64 / 128 / 256");
	static_assert(BR == 32u || BR == 64u, "metal4_flash_attn supports Br 32 / 64");
	static_assert(D == D_TILE || D == 2u * D_TILE, "D must be 1x or 2x D_TILE");

	const uint h  = tgid.x;
	const uint q0 = tgid.y * BR;
	if (h >= p.n_heads || q0 >= p.n_items)
		return;
	if constexpr (IS_SPLITK) {
		if (tgid.z >= p.n_splits || p.n_splits == 0u)
			return;
	}

	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	uint q_max = p.pos_base + min(q0 + BR, p.n_items) - 1u;
	if (p.has_bidir_mask != 0u) {
		const uint chunk_end = p.pos_base + p.n_items - 1u;
		const uint r_end     = min(BR, p.n_items - q0);
		for (uint rr = 0u; rr < r_end; rr++) {
			const uint q_r = p.pos_base + q0 + rr;
			const uint mk  = min(max(bidir_max_k[q0 + rr], q_r), chunk_end);
			q_max          = max(q_max, mk);
		}
	}
	const uint n_blk        = (q_max >> 4) + 1u;
	const uint q_min        = p.pos_base + q0;
	const uint tile_min_pos = swa_min_key_pos_metal(q_min, p.sliding_window, p.swa_is_chunked);
	const uint b_first      = tile_min_pos >> 4;

	uint s_blk_start = b_first;
	uint s_blk_end   = n_blk;
	if constexpr (IS_SPLITK) {
		const uint total_blks     = (n_blk > b_first) ? (n_blk - b_first) : 0u;
		const uint raw_bps        = (total_blks + p.n_splits - 1u) / p.n_splits;
		/* Align interior split boundaries to FA4_BC (2 KV blocks) to avoid wasted half-tiles. */
		const uint blks_per_split = (raw_bps + 1u) & ~1u;
		s_blk_start               = b_first + tgid.z * blks_per_split;
		s_blk_end                 = min(n_blk, s_blk_start + blks_per_split);
		if (s_blk_start >= s_blk_end) {
			if (tid < BR && (q0 + tid) < p.n_items) {
				const ulong idx =
					(ulong(q0 + tid) * ulong(p.n_heads) + ulong(h)) * ulong(p.n_splits) +
					ulong(tgid.z);
				ml_partial[idx] = float2(-INFINITY, 0.0f);
			}
			return;
		}
	}

	device const uint *bt           = block_tables + ulong(p.slot_id) * ulong(p.max_blocks_per_slot);
	const ulong        q_row_stride = ulong(p.n_heads) * ulong(D);
	const ulong        head_off     = ulong(h) * ulong(D);

	flash_attn_mpp_stage_q<D, BR, D_TILE>(tg.sh_Q, q, q0, q_row_stride, head_off,
					      p.n_items, p.kv_type_k, tid, sg, lane);

	if (tid < BR) {
		tg.sh_m[tid] = -INFINITY;
		tg.sh_l[tid] = 0.0f;
	}

	using tq_t  = tensor<threadgroup half, extents<int32_t, int32_t(D_TILE), int32_t(BR)>, tensor_inline>;
	using tkv_t = tensor<threadgroup half, extents<int32_t, int32_t(D_TILE), int32_t(FA4_BC)>, tensor_inline>;
	using tp_t  = tensor<threadgroup half, extents<int32_t, int32_t(FA4_BC), int32_t(BR)>, tensor_inline>;

	constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
		int32_t(BR), int32_t(FA4_BC), int32_t(D_TILE), false, true, false,
		mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
	constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
		int32_t(BR), int32_t(D_TILE), int32_t(FA4_BC), false, false, false,
		mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

	mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<FA4_NSG>> op_qk;
	mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<FA4_NSG>> op_pv;

	tq_t  tQ0(tg.sh_Q, extents<int32_t, int32_t(D_TILE), int32_t(BR)>());
	tkv_t tKV(tg.sh_KV, extents<int32_t, int32_t(D_TILE), int32_t(FA4_BC)>());
	tp_t  tP(tg.sh_P, extents<int32_t, int32_t(FA4_BC), int32_t(BR)>());

	auto cO0 = op_pv.template get_destination_cooperative_tensor<tp_t, tkv_t, float>();
	flash_attn_mpp_zero_coop(cO0);

	auto cO1 = op_pv.template get_destination_cooperative_tensor<tp_t, tkv_t, float>();
	if constexpr (D == 2u * D_TILE)
		flash_attn_mpp_zero_coop(cO1);

	const uint max_min_pos = swa_min_key_pos_metal(q_max, p.sliding_window, p.swa_is_chunked);
	const uint rows_per_sg = BR / FA4_NSG;
	const uint sg_r0       = sg * rows_per_sg;

	for (uint blk_idx = s_blk_start; blk_idx < s_blk_end; blk_idx += 2u) {
		const bool has_b1 = (blk_idx + 1u) < s_blk_end;
		const uint phys0  = (p.ring_blocks > 0u)
					    ? (p.slot_id * p.ring_blocks + (blk_idx % p.ring_blocks))
					    : bt[blk_idx];
		const uint phys1  = has_b1 ? ((p.ring_blocks > 0u)
						      ? (p.slot_id * p.ring_blocks +
							 ((blk_idx + 1u) % p.ring_blocks))
						      : bt[blk_idx + 1u])
					   : 0u;
		const uint kv_start = blk_idx << 4;

		/* 1. Stage K (slice 0) and accumulate S = Q @ K^T into registers cS. */
		flash_attn_mpp_stage_kv_pair<D_TILE>(tg.sh_KV, k_pool, phys0, phys1, has_b1, kvh,
						     kv_start, tile_min_pos, q_max, p.n_kv_heads,
						     p.k_row_bytes, p.kv_type_k, 0u, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		auto cS = op_qk.template get_destination_cooperative_tensor<tq_t, tkv_t, float>();
		flash_attn_mpp_zero_coop(cS);
		op_qk.run(tQ0, tKV, cS);

		if constexpr (D == 2u * D_TILE) {
			threadgroup_barrier(mem_flags::mem_threadgroup);
			flash_attn_mpp_stage_kv_pair<D_TILE>(tg.sh_KV, k_pool, phys0, phys1, has_b1, kvh,
							     kv_start, tile_min_pos, q_max, p.n_kv_heads,
							     p.k_row_bytes, p.kv_type_k, D_TILE, tid);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			tq_t tQ1(tg.sh_Q + BR * D_TILE, extents<int32_t, int32_t(D_TILE), int32_t(BR)>());
			op_qk.run(tQ1, tKV, cS);
		}

		/* 2. K in sh_KV is now dead: publish cS into aliased sh_S. */
		threadgroup_barrier(mem_flags::mem_threadgroup);
		tensor<threadgroup float, extents<int32_t, int32_t(FA4_BC), int32_t(BR)>, tensor_inline> tS(
			tg.sh_S, extents<int32_t, int32_t(FA4_BC), int32_t(BR)>());
		cS.store(tS);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		/* 3. 1-warp-per-row FP32 online softmax (Bc == 32 == simd_width). */
		const bool need_mask = !has_b1 ||
				       (kv_start + (FA4_BC - 1u) > p.pos_base + q0) ||
				       ((max_min_pos > 0u) && (kv_start < max_min_pos));
		const uint kv_col_pos = kv_start + lane;
		const uint valid_end  = s_blk_end << 4;
		bool       sg_grew    = false;

		for (uint rr = 0u; rr < rows_per_sg; rr++) {
			const uint r = sg_r0 + rr;
			float sv = tg.sh_S[r * FA4_BC + lane] * p.scale;
			if (p.attn_logit_softcap > 0.0f)
				sv = p.attn_logit_softcap *
				     tanh(clamp(sv / p.attn_logit_softcap, -15.0f, 15.0f));
			if (need_mask) {
				const uint q_pos   = p.pos_base + q0 + r;
				const uint max_k_r = (p.has_bidir_mask != 0u && (q0 + r) < p.n_items)
							     ? min(max(bidir_max_k[q0 + r], q_pos),
								   p.pos_base + p.n_items - 1u)
							     : q_pos;
				const uint min_pos = swa_min_key_pos_metal(
					q_pos, p.sliding_window, p.swa_is_chunked);
				if (kv_col_pos >= valid_end || kv_col_pos > max_k_r || kv_col_pos < min_pos)
					sv = -INFINITY;
			}

			const float mx    = simd_max(sv);
			const float m_old = tg.sh_m[r];
			const float l_old = tg.sh_l[r];
			const float m_new = max(m_old, mx);
			const bool  seen  = l_old > 0.0f;
			const bool  grew  = seen && (m_new > m_old);
			const float alpha = seen ? (grew ? exp(m_old - m_new) : 1.0f) : 0.0f;
			if (grew)
				sg_grew = true;

			const float pv = (sv > -1e30f) ? exp(sv - m_new) : 0.0f;
			const float ps = simd_sum(pv);
			tg.sh_P[r * FA4_BC + lane] = half(pv);
			if (lane == 0u) {
				tg.sh_m[r]     = m_new;
				tg.sh_l[r]     = l_old * alpha + ps;
				tg.sh_alpha[r] = alpha;
			}
		}
		if (lane == 0u)
			tg.sh_grew[sg] = sg_grew ? 1u : 0u;
		threadgroup_barrier(mem_flags::mem_threadgroup);

		/* 4. Register-resident O rescale (zero threadgroup spills). */
		const bool any_grew = (tg.sh_grew[0] | tg.sh_grew[1] | tg.sh_grew[2] | tg.sh_grew[3]) != 0u;
		if (any_grew) {
			flash_attn_mpp_rescale_coop(cO0, tg.sh_alpha);
			if constexpr (D == 2u * D_TILE)
				flash_attn_mpp_rescale_coop(cO1, tg.sh_alpha);
		}

		/* 5. Stage V (slice 0) into sh_KV and accumulate O += P @ V. */
		flash_attn_mpp_stage_kv_pair<D_TILE>(tg.sh_KV, v_pool, phys0, phys1, has_b1, kvh,
						     kv_start, tile_min_pos, q_max, p.n_kv_heads,
						     p.v_row_bytes, p.kv_type_v, 0u, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		op_pv.run(tP, tKV, cO0);

		if constexpr (D == 2u * D_TILE) {
			threadgroup_barrier(mem_flags::mem_threadgroup);
			flash_attn_mpp_stage_kv_pair<D_TILE>(tg.sh_KV, v_pool, phys0, phys1, has_b1, kvh,
							     kv_start, tile_min_pos, q_max, p.n_kv_heads,
							     p.v_row_bytes, p.kv_type_v, D_TILE, tid);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			op_pv.run(tP, tKV, cO1);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	/* Epilogue */
	if constexpr (IS_SPLITK) {
		(void)gate;
		(void)sinks;
		if (tid < BR) {
			const float m_r = tg.sh_m[tid];
			const float l_r = tg.sh_l[tid];
			tg.sh_inv_l[tid] = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
			if ((q0 + tid) < p.n_items) {
				const ulong idx =
					(ulong(q0 + tid) * ulong(p.n_heads) + ulong(h)) * ulong(p.n_splits) +
					ulong(tgid.z);
				ml_partial[idx] = float2(m_r, l_r);
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		#pragma unroll
		for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
			if (cO0.is_valid_element(i)) {
				const auto idx = cO0.get_multidimensional_index(i);
				const uint d   = uint(idx[0]);
				const uint r   = uint(idx[1]);
				if ((q0 + r) < p.n_items) {
					const ulong slot_idx =
						(ulong(q0 + r) * ulong(p.n_heads) + ulong(h)) * ulong(p.n_splits) +
						ulong(tgid.z);
					out[slot_idx * ulong(D) + ulong(d)] = cO0[i] * tg.sh_inv_l[r];
				}
			}
		}
		if constexpr (D == 2u * D_TILE) {
			#pragma unroll
			for (uint16_t i = 0; i < cO1.get_capacity(); ++i) {
				if (cO1.is_valid_element(i)) {
					const auto idx = cO1.get_multidimensional_index(i);
					const uint d   = D_TILE + uint(idx[0]);
					const uint r   = uint(idx[1]);
					if ((q0 + r) < p.n_items) {
						const ulong slot_idx =
							(ulong(q0 + r) * ulong(p.n_heads) + ulong(h)) * ulong(p.n_splits) +
							ulong(tgid.z);
						out[slot_idx * ulong(D) + ulong(d)] = cO1[i] * tg.sh_inv_l[r];
					}
				}
			}
		}
		return;
	} else {
		(void)ml_partial;
		const bool  has_sink = (p.has_attn_sinks != 0u);
		const float sink_val = has_sink ? sinks[h] : 0.0f;
		const bool  gated    = (p.has_output_gate != 0u);

		if (tid < BR)
			tg.sh_inv_l[tid] = flash_attn_mpp_inv_l(tg.sh_m[tid], tg.sh_l[tid], has_sink, sink_val);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (kv_type_is_rotated(p.kv_type_v)) {
			constexpr uint N_GRP = D / 32u;
			for (uint g = 0u; g < N_GRP; g++) {
				if (g < (D_TILE / 32u)) {
					#pragma unroll
					for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
						if (cO0.is_valid_element(i)) {
							const auto idx = cO0.get_multidimensional_index(i);
							const uint d   = uint(idx[0]);
							if ((d >> 5) == g) {
								const uint r = uint(idx[1]);
								tg.sh_O_rot[r * 32u + (d & 31u)] = cO0[i];
							}
						}
					}
				} else if constexpr (D == 2u * D_TILE) {
					const uint g_loc = g - (D_TILE / 32u);
					#pragma unroll
					for (uint16_t i = 0; i < cO1.get_capacity(); ++i) {
						if (cO1.is_valid_element(i)) {
							const auto idx = cO1.get_multidimensional_index(i);
							const uint d   = uint(idx[0]);
							if ((d >> 5) == g_loc) {
								const uint r = uint(idx[1]);
								tg.sh_O_rot[r * 32u + (d & 31u)] = cO1[i];
							}
						}
					}
				}
				threadgroup_barrier(mem_flags::mem_threadgroup);
				for (uint rr = 0u; rr < rows_per_sg; rr++) {
					const uint r = sg_r0 + rr;
					if ((q0 + r) >= p.n_items)
						continue;
					float val = kv_rht32_inverse_wave(
						tg.sh_O_rot[r * 32u + lane] * tg.sh_inv_l[r], lane);
					const ulong off =
						ulong(q0 + r) * q_row_stride + head_off + ulong(g * 32u + lane);
					if (gated)
						val *= sigmoid_f32(gate[off]);
					out[off] = val;
				}
				threadgroup_barrier(mem_flags::mem_threadgroup);
			}
		} else {
			#pragma unroll
			for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
				if (cO0.is_valid_element(i)) {
					const auto idx = cO0.get_multidimensional_index(i);
					const uint d   = uint(idx[0]);
					const uint r   = uint(idx[1]);
					if ((q0 + r) < p.n_items) {
						const ulong off = ulong(q0 + r) * q_row_stride + head_off + ulong(d);
						float val       = cO0[i] * tg.sh_inv_l[r];
						if (gated)
							val *= sigmoid_f32(gate[off]);
						out[off] = val;
					}
				}
			}
			if constexpr (D == 2u * D_TILE) {
				#pragma unroll
				for (uint16_t i = 0; i < cO1.get_capacity(); ++i) {
					if (cO1.is_valid_element(i)) {
						const auto idx = cO1.get_multidimensional_index(i);
						const uint d   = D_TILE + uint(idx[0]);
						const uint r   = uint(idx[1]);
						if ((q0 + r) < p.n_items) {
							const ulong off =
								ulong(q0 + r) * q_row_stride + head_off + ulong(d);
							float val = cO1[i] * tg.sh_inv_l[r];
							if (gated)
								val *= sigmoid_f32(gate[off]);
							out[off] = val;
						}
					}
				}
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Single-pass MPP FlashAttention entry points (Br = 32)                      */
/* -------------------------------------------------------------------------- */

kernel void gqa_attention_paged_flash_mpp_d64(device const float       *q            [[buffer(0)]],
					      device const uchar       *k_pool       [[buffer(1)]],
					      device const uchar       *v_pool       [[buffer(2)]],
					      device const float       *gate         [[buffer(3)]],
					      device float             *out          [[buffer(4)]],
					      device const uint        *block_tables [[buffer(5)]],
					      constant AttnPagedParams &p            [[buffer(6)]],
					      device const float       *sinks        [[buffer(7)]],
					      device const uint        *bidir_max_k  [[buffer(8)]],
					      uint2 tgid                             [[threadgroup_position_in_grid]],
					      uint  tid                              [[thread_index_in_threadgroup]],
					      uint  sg                               [[simdgroup_index_in_threadgroup]],
					      uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup FlashAttnMppTg<64u, 32u, 64u> tg;
	flash_attn_mpp_core<64u, 32u, 64u, false>(q, k_pool, v_pool, gate, out, block_tables,
						  nullptr, p, sinks, bidir_max_k, tg, uint3(tgid, 0u),
						  tid, sg, lane);
}

kernel void gqa_attention_paged_flash_mpp_d128(device const float       *q            [[buffer(0)]],
					       device const uchar       *k_pool       [[buffer(1)]],
					       device const uchar       *v_pool       [[buffer(2)]],
					       device const float       *gate         [[buffer(3)]],
					       device float             *out          [[buffer(4)]],
					       device const uint        *block_tables [[buffer(5)]],
					       constant AttnPagedParams &p            [[buffer(6)]],
					       device const float       *sinks        [[buffer(7)]],
					       device const uint        *bidir_max_k  [[buffer(8)]],
					       uint2 tgid                             [[threadgroup_position_in_grid]],
					       uint  tid                              [[thread_index_in_threadgroup]],
					       uint  sg                               [[simdgroup_index_in_threadgroup]],
					       uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup FlashAttnMppTg<128u, 32u, 128u> tg;
	flash_attn_mpp_core<128u, 32u, 128u, false>(q, k_pool, v_pool, gate, out, block_tables,
						    nullptr, p, sinks, bidir_max_k, tg, uint3(tgid, 0u),
						    tid, sg, lane);
}

kernel void gqa_attention_paged_flash_mpp_d256(device const float       *q            [[buffer(0)]],
					       device const uchar       *k_pool       [[buffer(1)]],
					       device const uchar       *v_pool       [[buffer(2)]],
					       device const float       *gate         [[buffer(3)]],
					       device float             *out          [[buffer(4)]],
					       device const uint        *block_tables [[buffer(5)]],
					       constant AttnPagedParams &p            [[buffer(6)]],
					       device const float       *sinks        [[buffer(7)]],
					       device const uint        *bidir_max_k  [[buffer(8)]],
					       uint2 tgid                             [[threadgroup_position_in_grid]],
					       uint  tid                              [[thread_index_in_threadgroup]],
					       uint  sg                               [[simdgroup_index_in_threadgroup]],
					       uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup FlashAttnMppTg<256u, 32u, 128u> tg;
	flash_attn_mpp_core<256u, 32u, 128u, false>(q, k_pool, v_pool, gate, out, block_tables,
						    nullptr, p, sinks, bidir_max_k, tg, uint3(tgid, 0u),
						    tid, sg, lane);
}

/* -------------------------------------------------------------------------- */
/* Single-pass MPP FlashAttention entry points (Br = 64, large-chunk variant) */
/* -------------------------------------------------------------------------- */

kernel void gqa_attention_paged_flash_mpp_br64_d64(device const float       *q            [[buffer(0)]],
						   device const uchar       *k_pool       [[buffer(1)]],
						   device const uchar       *v_pool       [[buffer(2)]],
						   device const float       *gate         [[buffer(3)]],
						   device float             *out          [[buffer(4)]],
						   device const uint        *block_tables [[buffer(5)]],
						   constant AttnPagedParams &p            [[buffer(6)]],
						   device const float       *sinks        [[buffer(7)]],
						   device const uint        *bidir_max_k  [[buffer(8)]],
						   uint2 tgid                             [[threadgroup_position_in_grid]],
						   uint  tid                              [[thread_index_in_threadgroup]],
						   uint  sg                               [[simdgroup_index_in_threadgroup]],
						   uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup FlashAttnMppTg<64u, 64u, 64u> tg;
	flash_attn_mpp_core<64u, 64u, 64u, false>(q, k_pool, v_pool, gate, out, block_tables,
						  nullptr, p, sinks, bidir_max_k, tg, uint3(tgid, 0u),
						  tid, sg, lane);
}

kernel void gqa_attention_paged_flash_mpp_br64_d128(device const float       *q            [[buffer(0)]],
						    device const uchar       *k_pool       [[buffer(1)]],
						    device const uchar       *v_pool       [[buffer(2)]],
						    device const float       *gate         [[buffer(3)]],
						    device float             *out          [[buffer(4)]],
						    device const uint        *block_tables [[buffer(5)]],
						    constant AttnPagedParams &p            [[buffer(6)]],
						    device const float       *sinks        [[buffer(7)]],
						    device const uint        *bidir_max_k  [[buffer(8)]],
						    uint2 tgid                             [[threadgroup_position_in_grid]],
						    uint  tid                              [[thread_index_in_threadgroup]],
						    uint  sg                               [[simdgroup_index_in_threadgroup]],
						    uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup FlashAttnMppTg<128u, 64u, 128u> tg;
	flash_attn_mpp_core<128u, 64u, 128u, false>(q, k_pool, v_pool, gate, out, block_tables,
						    nullptr, p, sinks, bidir_max_k, tg, uint3(tgid, 0u),
						    tid, sg, lane);
}

/* -------------------------------------------------------------------------- */
/* 2-Pass Split-K Pass 1 MPP FlashAttention entry points (Br = 32)            */
/* -------------------------------------------------------------------------- */

kernel void gqa_attention_paged_flash_mpp_splitk_d64(device const float       *q            [[buffer(0)]],
						     device const uchar       *k_pool       [[buffer(1)]],
						     device const uchar       *v_pool       [[buffer(2)]],
						     device const uint        *block_tables [[buffer(3)]],
						     device float             *o_partial    [[buffer(4)]],
						     device float2            *ml_partial   [[buffer(5)]],
						     constant AttnPagedParams &p            [[buffer(6)]],
						     device const uint        *bidir_max_k  [[buffer(7)]],
						     uint3 tgid                             [[threadgroup_position_in_grid]],
						     uint  tid                              [[thread_index_in_threadgroup]],
						     uint  sg                               [[simdgroup_index_in_threadgroup]],
						     uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup FlashAttnMppTg<64u, 32u, 64u> tg;
	flash_attn_mpp_core<64u, 32u, 64u, true>(q, k_pool, v_pool, nullptr, o_partial, block_tables,
						 ml_partial, p, nullptr, bidir_max_k, tg, tgid, tid,
						 sg, lane);
}

kernel void gqa_attention_paged_flash_mpp_splitk_d128(device const float       *q            [[buffer(0)]],
						      device const uchar       *k_pool       [[buffer(1)]],
						      device const uchar       *v_pool       [[buffer(2)]],
						      device const uint        *block_tables [[buffer(3)]],
						      device float             *o_partial    [[buffer(4)]],
						      device float2            *ml_partial   [[buffer(5)]],
						      constant AttnPagedParams &p            [[buffer(6)]],
						      device const uint        *bidir_max_k  [[buffer(7)]],
						      uint3 tgid                             [[threadgroup_position_in_grid]],
						      uint  tid                              [[thread_index_in_threadgroup]],
						      uint  sg                               [[simdgroup_index_in_threadgroup]],
						      uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup FlashAttnMppTg<128u, 32u, 128u> tg;
	flash_attn_mpp_core<128u, 32u, 128u, true>(q, k_pool, v_pool, nullptr, o_partial, block_tables,
						   ml_partial, p, nullptr, bidir_max_k, tg, tgid, tid,
						   sg, lane);
}

kernel void gqa_attention_paged_flash_mpp_splitk_d256(device const float       *q            [[buffer(0)]],
						      device const uchar       *k_pool       [[buffer(1)]],
						      device const uchar       *v_pool       [[buffer(2)]],
						      device const uint        *block_tables [[buffer(3)]],
						      device float             *o_partial    [[buffer(4)]],
						      device float2            *ml_partial   [[buffer(5)]],
						      constant AttnPagedParams &p            [[buffer(6)]],
						      device const uint        *bidir_max_k  [[buffer(7)]],
						      uint3 tgid                             [[threadgroup_position_in_grid]],
						      uint  tid                              [[thread_index_in_threadgroup]],
						      uint  sg                               [[simdgroup_index_in_threadgroup]],
						      uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup FlashAttnMppTg<256u, 32u, 128u> tg;
	flash_attn_mpp_core<256u, 32u, 128u, true>(q, k_pool, v_pool, nullptr, o_partial, block_tables,
						   ml_partial, p, nullptr, bidir_max_k, tg, tgid, tid,
						   sg, lane);
}

#endif /* CINDER_ENGINE_METAL4_FLASH_ATTN_METAL */
