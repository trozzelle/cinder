/*
 * Cinder: engine/kernels/metal_flash_attn.metal
 *
 * Stage 1B tiled paged FlashAttention prefill (Metal 3.1 simdgroup_matrix):
 *
 *   gqa_attention_paged_flash_d{64,128,256}
 *
 * Drop-in replacement for gqa_attention_paged on the single-slot, !is_batched prefill path
 * (n_items >= kFlashAttnMinTokens, head_dim in {64, 128, 256}). Same buffers, same
 * AttnPagedParams, same causal contract: query token t (position pos_base + t) attends to KV
 * positions [0, pos_base + t]. One threadgroup owns one (head, 32-token query tile) and streams
 * the paged KV prefix block by block, so each KV block is read once per 32 query tokens instead
 * of once per query token.
 *
 * Geometry
 *   Br = 32 query rows, Bc = 16 KV columns (== KV_BLOCK_SIZE: one KV tile is exactly one
 *   physical paged block, so every tile is a single block_tables lookup), 128 threads = 4
 *   simdgroups; simdgroup sg owns query rows sg*8 .. sg*8+7 for the whole kernel.
 *   Grid: (n_heads, ceil(n_items / 32), 1) threadgroups of 128 threads.
 *
 * Per KV block (all matrix products are FP16 inputs, FP32 accumulation; softmax is FP32):
 *   1. All threads stage K[16 x D] into sh_KV as half (F16 / Q8_0 / Q4_0 decoded by
 *      kv_load_elem; rows beyond the tile's last query position are zero).
 *   2. Each simdgroup computes S[8 x 16] = Q[8 x D] @ K^T with simdgroup_multiply_accumulate and
 *      stores it into sh_S.
 *   3. Each simdgroup runs the exact FP32 online softmax for its own 8 rows (causal mask only on
 *      the diagonal blocks), writes half(P) to sh_P and the running max / sum / rescale factor to
 *      sh_m / sh_l / sh_alpha. No threadgroup-wide barrier is needed for this step.
 *   4. Rows whose running max grew are rescaled in the O accumulators. simdgroup_matrix element
 *      ownership is not part of the documented MSL contract, so O is rescaled portably: every
 *      8x8 tile is stored to the simdgroup-private sh_o_fix tile, scaled per row by plain
 *      threadgroup loads/stores, and loaded back. Skipped when no row of the simdgroup grew.
 *   5. All threads stage V[16 x D] into sh_KV (aliasing K), then every simdgroup accumulates
 *      O[8 x D] += P[8 x 16] @ V[16 x D].
 * Epilogue: O / l, times sigmoid(gate) when has_output_gate != 0, stored as FP32.
 *
 * Threadgroup memory is static (FlashAttnTg<D>, <= 32 KiB even at D = 256, enforced below), so
 * the host sets no threadgroup memory length. No device or threadgroup atomics are used.
 *
 * This module must be #included by metal_ops.metal after the paged-KV helpers it reuses
 * (KV_BLOCK_SIZE, kv_pool_row_offset, kv_load_elem) and after metal_params.h /
 * metal_common.metal (AttnPagedParams, sigmoid_f32); nothing from them is redefined here
 * (ADR 0002 Invariant 6). Everything new is prefixed FA_ / flash_attn_ / FlashAttn.
 */
#ifndef CINDER_METAL_FLASH_ATTN_METAL
#define CINDER_METAL_FLASH_ATTN_METAL

constant uint FA_BR      = 32u;  /* query rows per threadgroup */
constant uint FA_BC      = 16u;  /* KV columns per tile == KV_BLOCK_SIZE */
constant uint FA_NSG     = 4u;   /* simdgroups per threadgroup; each owns 8 query rows */
constant uint FA_THREADS = 128u; /* FA_NSG * 32 */
constant uint FA_PAD     = 8u;   /* half-element row pad of sh_Q / sh_KV: FA_LD = D + FA_PAD */

static_assert(FA_BC == KV_BLOCK_SIZE,
	      "flash attention KV tile must be exactly one paged KV block");
static_assert(FA_BR == FA_NSG * 8u && FA_THREADS == FA_NSG * 32u,
	      "each simdgroup must own exactly one 8-row fragment of the query tile");

/*
 * Threadgroup working set of one (head, query tile). Row strides:
 *   sh_Q, sh_KV  FA_LD = D + FA_PAD halves (rows stay 16-byte aligned, rows spread across banks)
 *   sh_S         FA_BC floats, sh_P  FA_BC halves
 * sh_S / sh_P are float4 / half4 typed so the softmax moves four columns per lane per access with
 * guaranteed alignment; simdgroup_store / simdgroup_load view them through float / half pointers.
 * sh_S, sh_P, sh_m, sh_l, sh_alpha and the sh_o_fix tile of simdgroup sg are only ever touched by
 * simdgroup sg (rows sg*8 .. sg*8+7), so simdgroup_barrier is enough to order them.
 */
template <uint D>
struct FlashAttnTg {
	union {
		half  sh_Q[FA_BR * (D + FA_PAD)];
		float sh_O_rot[FA_NSG * 8u * 32u];
	};
	float4 sh_S[FA_BR * FA_BC / 4u];
	half   sh_KV[FA_BC * (D + FA_PAD)];
	half4  sh_P[FA_BR * FA_BC / 4u];
	float  sh_o_fix[FA_NSG * 64u];
	float  sh_m[FA_BR];
	float  sh_l[FA_BR];
	float  sh_alpha[FA_BR];
};

static_assert(sizeof(FlashAttnTg<64u>) <= 32768u &&
	      sizeof(FlashAttnTg<128u>) <= 32768u &&
	      sizeof(FlashAttnTg<256u>) <= 32768u,
	      "flash attention threadgroup working set must fit in 32 KiB");

/*
 * Stage one 16 x D paged KV tile (physical block `phys`, KV head `kvh`) into sh_KV as half with
 * row stride D + FA_PAD. Consecutive threads take consecutive elements of a row. Rows whose
 * position kv_start + j is beyond q_max, or before the tile's first visible sliding-window position
 * tile_min_pos (possibly a stale ring slot), are zero: no query of the tile can see them, but they may
 * be unwritten pool memory and a zero softmax weight times a NaN bit pattern would still poison
 * the P @ V accumulation.
 */
template <uint D>
inline void flash_attn_stage_kv(threadgroup half     *sh_KV,
				device const uchar   *pool,
				uint                  phys,
				uint                  kvh,
				uint                  kv_start,
				uint                  tile_min_pos,
				uint                  q_max,
				uint                  n_kv_heads,
				uint                  row_bytes,
				uint                  kv_type,
				uint                  tid)
{
	#pragma unroll
	for (uint i = 0u; i < (FA_BC * D) / FA_THREADS; i++) {
		const uint idx = tid + i * FA_THREADS;
		const uint j   = idx / D;
		const uint d   = idx % D;
		float v = 0.0f;
		if (kv_start + j >= tile_min_pos && kv_start + j <= q_max) {
			device const uchar *row =
				pool + kv_pool_row_offset(phys, kvh, j, n_kv_heads, row_bytes);
			v = kv_load_elem(kv_type, row, d);
			if (kv_type == KV_TYPE_BF16)
				v = clamp(v, -65504.0f, 65504.0f);
		}
		sh_KV[j * (D + FA_PAD) + d] = half(v);
	}
}

inline float flash_attn_inv_l(float m_old, float l_old, bool has_sink, float sink_val)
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

template <uint D>
inline void gqa_attention_paged_flash_impl(device const float         *q,
					   device const uchar         *k_pool,
					   device const uchar         *v_pool,
					   device const float         *gate,
					   device float               *out,
					   device const uint          *block_tables,
					   constant AttnPagedParams   &p,
					   device const float         *sinks,
					   device const uint          *bidir_max_k,
					   threadgroup FlashAttnTg<D> &tg,
					   uint2                       tgid,
					   uint                        tid,
					   uint                        sg,
					   uint                        lane)
{
	static_assert(D == 64u || D == 128u || D == 256u,
		      "flash attention supports head_dim 64 / 128 / 256");
	constexpr uint FA_LD = D + FA_PAD;
	constexpr uint NT    = D / 8u; /* 8-column tiles across head_dim */

	const uint h  = tgid.x;
	const uint q0 = tgid.y * FA_BR;
	if (h >= p.n_heads || q0 >= p.n_items)
		return;

	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	/* Last visible key position of the tile; KV blocks 0 .. q_max >> 4 are the only visible ones. */
	uint q_max = p.pos_base + min(q0 + FA_BR, p.n_items) - 1u;
	if (p.has_bidir_mask != 0u) {
		const uint chunk_end = p.pos_base + p.n_items - 1u;
		const uint r_end     = min(FA_BR, p.n_items - q0);
		for (uint rr = 0u; rr < r_end; rr++) {
			const uint q_r = p.pos_base + q0 + rr;
			const uint mk  = min(max(bidir_max_k[q0 + rr], q_r), chunk_end);
			q_max          = max(q_max, mk);
		}
	}
	const uint n_blk = (q_max >> 4) + 1u;

	/* Sliding/chunked window: the tile's first query has minimum visible key tile_min_pos; earlier blocks are skipped. */
	const uint q_min        = p.pos_base + q0;
	const uint tile_min_pos = swa_min_key_pos_metal(q_min, p.sliding_window, p.swa_is_chunked);
	const uint b_first      = tile_min_pos >> 4;

	device const uint *bt = block_tables + ulong(p.slot_id) * ulong(p.max_blocks_per_slot);

	threadgroup half  *sh_Q   = tg.sh_Q;
	threadgroup half  *sh_KV  = tg.sh_KV;
	threadgroup float *sh_S   = (threadgroup float *)tg.sh_S;
	threadgroup half  *sh_P   = (threadgroup half *)tg.sh_P;
	threadgroup float *o_fix  = tg.sh_o_fix + sg * 64u; /* simdgroup-private 8x8 tile */

	/* Q[q0 + r, h, d] -> sh_Q[r, d] (half), zero for rows past the last query token. */
	const ulong q_row_stride = ulong(p.n_heads) * ulong(D);
	const ulong head_off     = ulong(h) * ulong(D);
	if (kv_type_is_rotated(p.kv_type_k)) {
		constexpr uint N_GRP        = D / 32u;
		constexpr uint TOTAL_CHUNKS = FA_BR * N_GRP;
		for (uint chunk = sg; chunk < TOTAL_CHUNKS; chunk += FA_NSG) {
			const uint r = chunk / N_GRP;
			const uint g = chunk % N_GRP;
			const uint d = g * 32u + lane;
			float v = 0.0f;
			if (q0 + r < p.n_items)
				v = q[ulong(q0 + r) * q_row_stride + head_off + ulong(d)];
			v = kv_rht32_forward_wave(v, lane);
			sh_Q[r * FA_LD + d] = half(v);
		}
	} else {
		#pragma unroll
		for (uint i = 0u; i < (FA_BR * D) / FA_THREADS; i++) {
			const uint idx = tid + i * FA_THREADS;
			const uint r   = idx / D;
			const uint d   = idx % D;
			float v = 0.0f;
			if (q0 + r < p.n_items)
				v = q[ulong(q0 + r) * q_row_stride + head_off + ulong(d)];
			sh_Q[r * FA_LD + d] = half(v);
		}
	}

	if (tid < FA_BR) {
		tg.sh_m[tid] = -INFINITY;
		tg.sh_l[tid] = 0.0f;
	}

	simdgroup_float8x8 o[NT];
	#pragma unroll
	for (uint t = 0u; t < NT; t++)
		o[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

	/* Softmax lane mapping: lane -> row sg*8 + (lane >> 2), columns 4*(lane & 3) .. +3. */
	const uint rr = lane >> 2;
	const uint r  = sg * 8u + rr;
	const uint qd = lane & 3u;

	for (uint blk_idx = b_first; blk_idx < n_blk; blk_idx++) {
		const uint phys     = (p.ring_blocks > 0u)
					      ? (p.slot_id * p.ring_blocks + (blk_idx % p.ring_blocks))
					      : bt[blk_idx];
		const uint kv_start = blk_idx << 4;

		/* 1. K tile -> sh_KV (the barrier also publishes sh_Q / sh_m / sh_l on the first pass). */
		flash_attn_stage_kv<D>(sh_KV, k_pool, phys, kvh, kv_start, tile_min_pos, q_max,
				       p.n_kv_heads, p.k_row_bytes, p.kv_type_k, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		/* 2. S[8 x 16] = Q[8 x D] @ K^T[D x 16], FP32 accumulation. */
		simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
		simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
		#pragma unroll
		for (uint d0 = 0u; d0 < D; d0 += 8u) {
			simdgroup_half8x8 qa;
			simdgroup_half8x8 kb0;
			simdgroup_half8x8 kb1;
			simdgroup_load(qa, sh_Q + (sg * 8u) * FA_LD + d0, FA_LD);
			simdgroup_load(kb0, sh_KV + d0, FA_LD, ulong2(0, 0), true);
			simdgroup_load(kb1, sh_KV + 8u * FA_LD + d0, FA_LD, ulong2(0, 0), true);
			simdgroup_multiply_accumulate(s0, qa, kb0, s0);
			simdgroup_multiply_accumulate(s1, qa, kb1, s1);
		}
		simdgroup_store(s0, sh_S + (sg * 8u) * FA_BC, FA_BC);
		simdgroup_store(s1, sh_S + (sg * 8u) * FA_BC + 8u, FA_BC);
		simdgroup_barrier(mem_flags::mem_threadgroup);

		/* 3. Exact FP32 online softmax over this simdgroup's 8 rows. */
		float4 sv = tg.sh_S[r * 4u + qd] * p.scale;
		if (p.attn_logit_softcap > 0.0f)
			sv = p.attn_logit_softcap * tanh(clamp(sv / p.attn_logit_softcap, -15.0f, 15.0f));
		/* Only blocks reaching past the tile's first query position need the causal mask; only blocks
		 * touching the lower window edge of some query of the tile need the sliding/chunked window mask. */
		const uint max_min_pos = swa_min_key_pos_metal(q_max, p.sliding_window, p.swa_is_chunked);
		const bool need_swa    = (max_min_pos > 0u) && (kv_start < max_min_pos);
		if ((kv_start + (FA_BC - 1u) > p.pos_base + q0) || need_swa) {
			const uint q_pos   = p.pos_base + q0 + r;
			const uint max_k_r = (p.has_bidir_mask != 0u && (q0 + r) < p.n_items)
						     ? min(max(bidir_max_k[q0 + r], q_pos),
							   p.pos_base + p.n_items - 1u)
						     : q_pos;
			const uint kv_c    = kv_start + 4u * qd;
			const uint min_pos = swa_min_key_pos_metal(q_pos, p.sliding_window, p.swa_is_chunked);
			sv.x = (kv_c + 0u > max_k_r || kv_c + 0u < min_pos) ? -INFINITY : sv.x;
			sv.y = (kv_c + 1u > max_k_r || kv_c + 1u < min_pos) ? -INFINITY : sv.y;
			sv.z = (kv_c + 2u > max_k_r || kv_c + 2u < min_pos) ? -INFINITY : sv.z;
			sv.w = (kv_c + 3u > max_k_r || kv_c + 3u < min_pos) ? -INFINITY : sv.w;
		}

		float mx = max(max(sv.x, sv.y), max(sv.z, sv.w));
		mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
		mx = max(mx, simd_shuffle_xor(mx, ushort(2)));

		const float m_old = tg.sh_m[r];
		const float l_old = tg.sh_l[r];
		const float m_new = max(m_old, mx);
		/* l_old == 0: no unmasked entry seen yet, O is still zero (nothing to rescale). */
		const bool  seen  = l_old > 0.0f;
		const bool  grew  = seen && (m_new > m_old);
		const float alpha = seen ? (grew ? exp(m_old - m_new) : 1.0f) : 0.0f;

		float4 pv;
		pv.x = (sv.x > -1e30f) ? exp(sv.x - m_new) : 0.0f;
		pv.y = (sv.y > -1e30f) ? exp(sv.y - m_new) : 0.0f;
		pv.z = (sv.z > -1e30f) ? exp(sv.z - m_new) : 0.0f;
		pv.w = (sv.w > -1e30f) ? exp(sv.w - m_new) : 0.0f;
		float ps = (pv.x + pv.y) + (pv.z + pv.w);
		ps += simd_shuffle_xor(ps, ushort(1));
		ps += simd_shuffle_xor(ps, ushort(2));

		tg.sh_P[r * 4u + qd] = half4(pv);
		if (qd == 0u) {
			tg.sh_m[r]     = m_new;
			tg.sh_l[r]     = l_old * alpha + ps;
			tg.sh_alpha[r] = alpha;
		}
		simdgroup_barrier(mem_flags::mem_threadgroup);

		/* 4. Rescale O by alpha, only when a row of this simdgroup raised its running max. */
		if (simd_any(grew)) {
			/* lane owns tile elements lane and lane + 32: rows lane >> 3 and (lane >> 3) + 4. */
			const float a_lo = tg.sh_alpha[sg * 8u + (lane >> 3)];
			const float a_hi = tg.sh_alpha[sg * 8u + (lane >> 3) + 4u];
			#pragma unroll
			for (uint t = 0u; t < NT; t++) {
				simdgroup_store(o[t], o_fix, 8u);
				simdgroup_barrier(mem_flags::mem_threadgroup);
				o_fix[lane]       *= a_lo;
				o_fix[lane + 32u] *= a_hi;
				simdgroup_barrier(mem_flags::mem_threadgroup);
				simdgroup_load(o[t], o_fix, 8u);
				simdgroup_barrier(mem_flags::mem_threadgroup);
			}
		}

		/* 5. V tile -> sh_KV. Every simdgroup must be done reading K before it is overwritten. */
		threadgroup_barrier(mem_flags::mem_threadgroup);
		flash_attn_stage_kv<D>(sh_KV, v_pool, phys, kvh, kv_start, tile_min_pos, q_max,
				       p.n_kv_heads, p.v_row_bytes, p.kv_type_v, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		/* O[8 x D] += P[8 x 16] @ V[16 x D]: two 8-deep steps per 8x8 output tile. */
		simdgroup_half8x8 pa0;
		simdgroup_half8x8 pa1;
		simdgroup_load(pa0, sh_P + (sg * 8u) * FA_BC, FA_BC);
		simdgroup_load(pa1, sh_P + (sg * 8u) * FA_BC + 8u, FA_BC);
		#pragma unroll
		for (uint t = 0u; t < NT; t++) {
			simdgroup_half8x8 vb0;
			simdgroup_half8x8 vb1;
			simdgroup_load(vb0, sh_KV + t * 8u, FA_LD);
			simdgroup_load(vb1, sh_KV + 8u * FA_LD + t * 8u, FA_LD);
			simdgroup_multiply_accumulate(o[t], pa0, vb0, o[t]);
			simdgroup_multiply_accumulate(o[t], pa1, vb1, o[t]);
		}
		/* Everyone is done reading V (and sh_P) before the next pass restages K. */
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	/*
	 * Epilogue: out[(q0 + row) * n_heads * D + h * D + d] = O / l (* sigmoid(gate)). Each lane
	 * owns tile elements lane (row er) and lane + 32 (row er + 4) of every 8x8 O tile, read back
	 * through the simdgroup-private o_fix tile. sh_l is final: the loop ends in a barrier.
	 */
	const uint  er       = lane >> 3;
	const uint  r_lo     = sg * 8u + er;
	const uint  r_hi     = r_lo + 4u;
	const bool  has_sink = (p.has_attn_sinks != 0u);
	const float sink_val = has_sink ? sinks[h] : 0.0f;
	const float inv_lo   = flash_attn_inv_l(tg.sh_m[r_lo], tg.sh_l[r_lo], has_sink, sink_val);
	const float inv_hi   = flash_attn_inv_l(tg.sh_m[r_hi], tg.sh_l[r_hi], has_sink, sink_val);
	const bool  ok_lo    = (q0 + r_lo) < p.n_items;
	const bool  ok_hi    = (q0 + r_hi) < p.n_items;
	const bool  gated    = p.has_output_gate != 0u;
	const ulong col      = head_off + ulong(lane & 7u);
	const ulong off_lo   = ulong(q0 + r_lo) * q_row_stride + col;
	const ulong off_hi   = ulong(q0 + r_hi) * q_row_stride + col;
	if (kv_type_is_rotated(p.kv_type_v)) {
		constexpr uint N_GRP = D / 32u;
		threadgroup float *o_grp = tg.sh_O_rot + sg * 256u;
		for (uint g = 0u; g < N_GRP; g++) {
			#pragma unroll
			for (uint k = 0u; k < 4u; k++)
				simdgroup_store(o[g * 4u + k], o_grp + k * 8u, 32u);
			simdgroup_barrier(mem_flags::mem_threadgroup);
			for (uint rr_o = 0u; rr_o < 8u; rr_o++) {
				const uint row = sg * 8u + rr_o;
				if (q0 + row >= p.n_items)
					continue;
				const float inv_row =
					flash_attn_inv_l(tg.sh_m[row], tg.sh_l[row], has_sink, sink_val);
				float val = kv_rht32_inverse_wave(o_grp[rr_o * 32u + lane] * inv_row, lane);
				const ulong off = ulong(q0 + row) * q_row_stride + head_off + ulong(g * 32u + lane);
				if (gated)
					val *= sigmoid_f32(gate[off]);
				out[off] = val;
			}
			simdgroup_barrier(mem_flags::mem_threadgroup);
		}
	} else {
		#pragma unroll
		for (uint t = 0u; t < NT; t++) {
			simdgroup_store(o[t], o_fix, 8u);
			simdgroup_barrier(mem_flags::mem_threadgroup);
			float v_lo = o_fix[lane] * inv_lo;
			float v_hi = o_fix[lane + 32u] * inv_hi;
			const ulong dcol = ulong(t * 8u);
			if (ok_lo) {
				if (gated)
					v_lo *= sigmoid_f32(gate[off_lo + dcol]);
				out[off_lo + dcol] = v_lo;
			}
			if (ok_hi) {
				if (gated)
					v_hi *= sigmoid_f32(gate[off_hi + dcol]);
				out[off_hi + dcol] = v_hi;
			}
			simdgroup_barrier(mem_flags::mem_threadgroup);
		}
	}
}

kernel void gqa_attention_paged_flash_d64(device const float       *q            [[buffer(0)]],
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
	threadgroup FlashAttnTg<64u> tg;
	gqa_attention_paged_flash_impl<64u>(q, k_pool, v_pool, gate, out, block_tables, p, sinks,
					    bidir_max_k, tg, tgid, tid, sg, lane);
}

kernel void gqa_attention_paged_flash_d128(device const float       *q            [[buffer(0)]],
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
	threadgroup FlashAttnTg<128u> tg;
	gqa_attention_paged_flash_impl<128u>(q, k_pool, v_pool, gate, out, block_tables, p, sinks,
					     bidir_max_k, tg, tgid, tid, sg, lane);
}

kernel void gqa_attention_paged_flash_d256(device const float       *q            [[buffer(0)]],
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
	threadgroup FlashAttnTg<256u> tg;
	gqa_attention_paged_flash_impl<256u>(q, k_pool, v_pool, gate, out, block_tables, p, sinks,
					     bidir_max_k, tg, tgid, tid, sg, lane);
}

#endif /* CINDER_METAL_FLASH_ATTN_METAL */
