/*
 * Cinder Stage 1B: engine/kernels/hip_flash_attn.hip
 *
 * Tiled paged FlashAttention prefill for AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32):
 *   gqa_attention_paged_flash_d64 / _d128 / _d256   (head_dim = 64 / 128 / 256)
 *
 * Replaces the one-query-token-per-workgroup scalar gqa_attention_paged on contiguous single-slot
 * prefill (!is_batched): a workgroup owns 64 query rows of one head and streams the paged KV prefix
 * once, in 16-key tiles that line up 1:1 with the 16-token physical KV blocks (KV_BLOCK_SIZE).
 * Query token t of the call sits at absolute position pos_base + t and attends keys
 * [0, pos_base + t], exactly like gqa_attention_paged with seq_len = pos_base + t + 1.
 *
 * Numerics: FP16 Q / K / V / P operands on v_wmma_f32_16x16x16_f16 with FP32 accumulation; the
 * online softmax statistics, the O accumulator and the epilogue stay FP32. K and V are dequantized
 * on the fly from the paged pool (F16 / Q8_0 / Q4_0, chosen independently for K and V) through the
 * shared kv_load_elem(), so all 9 (kv_type_k, kv_type_v) pairs run in a single kernel body.
 *
 * Launch contract (extern "C", plain scalar / pointer arguments):
 *   grid (n_heads, ceil(n_items / 64), 1), block (128, 1, 1), no dynamic LDS
 *   q, gate, out : FP32 [n_items, n_heads, head_dim]   (gate is read only when has_output_gate != 0)
 *   k_pool/v_pool: paged pool [num_blocks, n_kv_heads, KV_BLOCK_SIZE, row_bytes]
 *   block_tables : [slot_id * max_blocks_per_slot + blk_idx] -> physical block (single slot_id)
 *
 * Dependencies: #included by r9700_ops.hip; the paged-KV helpers (KV_TYPE_*, KV_BLOCK_SIZE, KV_BLOCK_SHIFT,
 * kv_pool_row_offset, kv_load_elem) come from hip_common.hip, which this file consumes and never redefines;
 * the WMMA fragment/step primitives and scalar activations come from hip_wmma.hip / hip_common.hip.
 * Zero atomics (PCIe or global): every reduction is a wave32 shuffle or an LDS barrier hand-off.
 *
 * LDS layout (static, FP16, <= 64 KiB per workgroup):
 *   sh_Q [64 x (D + 8)]                 Q tile, resident for the whole KV sweep
 *   sh_KV[max(16 x (D + 8), D x 20)]    aliased: K tile [16][D + 8], then V transposed V_t[D][20]
 *   sh_P [64 x 20]                      softmax probabilities of the current KV block (wave-private rows)
 *   D = 64: 14,336 B   D = 128: 25,088 B   D = 256: 46,592 B
 * The +8 / +4 element pads keep every WMMA fragment row 16-byte (Q / K) or 8-byte (P / V_t) aligned
 * while spreading consecutive fragment rows across LDS banks.
 *
 * Wave32 C/D layout (see hip_wmma.hip): lane holds column wmma_c_col(lane) = lane & 15 and VGPR e
 * holds row wmma_c_row(lane, e) = (lane >> 4) * 8 + e. Wave w owns Q rows [16w, 16w + 16), so
 *   - a score tile S[16 x 16] keeps each softmax row inside the 16 lanes of one half-wave: row max /
 *     row sum are xor-shuffles (8, 4, 2, 1) that never leave the half-wave, with zero LDS traffic;
 *   - the O accumulators (f32x8 o[D / 16]) map VGPR e to the same Q row as S, so the online-softmax
 *     rescale o *= alpha is 8 register multiplies per 16-column tile with no LDS round trip;
 *   - sh_P rows written by a wave are read back (as the A operand of P @ V) only by that same wave.
 */
#ifndef CINDER_HIP_FLASH_ATTN_HIP
#define CINDER_HIP_FLASH_ATTN_HIP

#include "hip_common.hip"

static constexpr uint32_t FA_BR      = 64u;  /* query rows per workgroup (4 waves x 16)            */
static constexpr uint32_t FA_BC      = 16u;  /* keys per step == one physical paged KV block       */
static constexpr uint32_t FA_P_LD    = 20u;  /* sh_P / V_t row stride: 16 keys + 4 element pad     */
static constexpr uint32_t FA_THREADS = 128u; /* 4 wave32s                                          */

/* Pseudo KV format for an unrecognized kv_type: every element decodes to 0 (kv_load_elem fallthrough). */
static constexpr uint32_t FA_KV_TYPE_NONE = 0xFFFFFFFFu;

static_assert(FA_BC == KV_BLOCK_SIZE, "FlashAttention key tile must equal the paged KV block size");
static_assert(FA_BC == 16u, "one P @ V WMMA k-step must cover exactly one KV block");
static_assert(FA_BR == (FA_THREADS >> 5) * 16u, "each wave32 owns 16 query rows");

/* Half-wave (16-lane) reductions: valid for a WMMA C/D row, which lives in one half-wave. */
__device__ __forceinline__ float fa_halfwave_max(float v)
{
	v = fmaxf(v, __shfl_xor(v, 8, 32));
	v = fmaxf(v, __shfl_xor(v, 4, 32));
	v = fmaxf(v, __shfl_xor(v, 2, 32));
	v = fmaxf(v, __shfl_xor(v, 1, 32));
	return v;
}

__device__ __forceinline__ float fa_halfwave_sum(float v)
{
	v += __shfl_xor(v, 8, 32);
	v += __shfl_xor(v, 4, 32);
	v += __shfl_xor(v, 2, 32);
	v += __shfl_xor(v, 1, 32);
	return v;
}

/*
 * Stage the 64-row Q tile of head h as FP16: sh_Q[r][d] = Q[q0 + r, h, d]. Rows past n_items are
 * zero-filled so tail rows feed the matrix core finite zeros. The loads are unconditional (tail rows
 * reload the last valid row and are then zeroed) so the whole unrolled batch is in flight at once.
 */
template <uint32_t D>
__device__ __forceinline__ void fa_stage_q_tile(_Float16    *sh_Q,
						const float *q,
						uint32_t     q0,
						uint32_t     n_items,
						uint32_t     n_heads,
						uint32_t     h,
						uint32_t     tid)
{
	constexpr uint32_t LD    = D + 8u;
	constexpr uint32_t CH    = D / 4u;                    /* float4 chunks per row */
	constexpr uint32_t ITERS = (FA_BR * CH) / FA_THREADS; /* D / 8                 */
#pragma unroll
	for (uint32_t i = 0u; i < ITERS; i++) {
		const uint32_t idx  = tid + i * FA_THREADS;
		const uint32_t r    = idx / CH;
		const uint32_t c    = idx % CH;
		const uint32_t t    = q0 + r;
		const uint32_t tc   = (t < n_items) ? t : (n_items - 1u); /* n_items >= 1 here */
		const uint64_t base = (static_cast<uint64_t>(tc) * static_cast<uint64_t>(n_heads) +
				       static_cast<uint64_t>(h)) * static_cast<uint64_t>(D);
		const float4 f  = *reinterpret_cast<const float4 *>(q + base + 4u * c);
		const bool   ok = t < n_items;
		const float  v0 = ok ? f.x : 0.0f;
		const float  v1 = ok ? f.y : 0.0f;
		const float  v2 = ok ? f.z : 0.0f;
		const float  v3 = ok ? f.w : 0.0f;
		uint2 w;
		w.x = wmma_pack2<_Float16>(v0, v1);
		w.y = wmma_pack2<_Float16>(v2, v3);
		__builtin_memcpy(sh_Q + r * LD + 4u * c, &w, sizeof(w));
	}
}

/*
 * Cooperatively dequantize one 16-key paged KV block of head kvh (phys = physical block id) into
 * LDS as FP16. Rows >= n_valid (positions past the tile's last query, possibly never-written pool
 * memory) are zero-filled so a masked probability of 0 can never meet a NaN / Inf value row.
 *   TRANSPOSED == false : K tile, row-major   sh[k * (D + 8) + d]   (B operand of S = Q K^T)
 *   TRANSPOSED == true  : V tile, transposed  sh[d * FA_P_LD + k]   (B operand of O += P V)
 * Consecutive threads take consecutive column pairs of one row, so global reads are coalesced.
 * KV_TYPE is a compile-time constant (see fa_stage_kv_block), which folds kv_load_elem down to a
 * single format; the loop body is branch-free (invalid rows reload the last valid row and are then
 * zeroed), so every global load of the unrolled batch is issued before the first one is consumed.
 */
template <uint32_t D, bool TRANSPOSED, uint32_t KV_TYPE>
__device__ __forceinline__ void fa_stage_kv_rows(_Float16      *sh,
						 const uint8_t *pool,
						 uint32_t       phys,
						 uint32_t       kvh,
						 uint32_t       n_kv_heads,
						 uint32_t       row_bytes,
						 uint32_t       n_valid,
						 uint32_t       tid)
{
	const uint32_t last = n_valid - 1u; /* n_valid >= 1 */
	if constexpr (KV_TYPE == KV_TYPE_F16 && (D & 3u) == 0u) {
		if (((reinterpret_cast<uintptr_t>(pool) & 7u) == 0u) && ((row_bytes & 7u) == 0u)) {
			constexpr uint32_t QUADS_D = D / 4u;
			constexpr uint32_t QITERS  = (FA_BC * QUADS_D) / FA_THREADS; /* D / 32 */
			static_assert((FA_THREADS % QUADS_D) == 0u, "FA_THREADS must be a multiple of D/4");
			constexpr uint32_t K_STEP  = FA_THREADS / QUADS_D;
			const uint32_t     k_base  = tid / QUADS_D;
			const uint32_t     d       = (tid % QUADS_D) * 4u; /* 4-aligned head-dim col */
			const uint64_t     d_bytes = static_cast<uint64_t>(d) * 2ull;
			auto stage_quad = [&](uint32_t i) __attribute__((always_inline)) {
				const uint32_t k    = k_base + i * K_STEP;
				const uint8_t *row  = pool + kv_pool_row_offset(phys, kvh, (k < n_valid) ? k : last,
										n_kv_heads, row_bytes);
				const uint2 raw = *reinterpret_cast<const uint2 *>(row + d_bytes);
				const uint2 pk  = (k < n_valid) ? raw : make_uint2(0u, 0u);
				if constexpr (TRANSPOSED) {
					const uint16_t h0 = static_cast<uint16_t>(pk.x & 0xFFFFu);
					const uint16_t h1 = static_cast<uint16_t>(pk.x >> 16);
					const uint16_t h2 = static_cast<uint16_t>(pk.y & 0xFFFFu);
					const uint16_t h3 = static_cast<uint16_t>(pk.y >> 16);
					__builtin_memcpy(sh + (d + 0u) * FA_P_LD + k, &h0, sizeof(h0));
					__builtin_memcpy(sh + (d + 1u) * FA_P_LD + k, &h1, sizeof(h1));
					__builtin_memcpy(sh + (d + 2u) * FA_P_LD + k, &h2, sizeof(h2));
					__builtin_memcpy(sh + (d + 3u) * FA_P_LD + k, &h3, sizeof(h3));
				} else {
					__builtin_memcpy(sh + k * (D + 8u) + d, &pk, sizeof(pk));
				}
			};
			if constexpr (D >= 256u) {
#pragma unroll 2
				for (uint32_t i = 0u; i < QITERS; i++)
					stage_quad(i);
			} else {
#pragma unroll
				for (uint32_t i = 0u; i < QITERS; i++)
					stage_quad(i);
			}
			return;
		}
	}

	constexpr uint32_t HALF_D = D / 2u;
	constexpr uint32_t ITERS  = (FA_BC * HALF_D) / FA_THREADS; /* D / 16 */
	auto stage_pair = [&](uint32_t i) __attribute__((always_inline)) {
		const uint32_t pair = tid + i * FA_THREADS;
		const uint32_t k    = pair / HALF_D;         /* key row inside the block */
		const uint32_t d    = (pair % HALF_D) * 2u;  /* even head-dim column     */
		const uint8_t *row  = pool + kv_pool_row_offset(phys, kvh, (k < n_valid) ? k : last,
								n_kv_heads, row_bytes);
		const float l0 = kv_load_elem(KV_TYPE, row, d);
		const float l1 = kv_load_elem(KV_TYPE, row, d + 1u);
		const float v0 = (k < n_valid) ? l0 : 0.0f;
		const float v1 = (k < n_valid) ? l1 : 0.0f;
		if constexpr (TRANSPOSED) {
			sh[d * FA_P_LD + k]        = static_cast<_Float16>(v0);
			sh[(d + 1u) * FA_P_LD + k] = static_cast<_Float16>(v1);
		} else {
			const uint32_t pk = wmma_pack2<_Float16>(v0, v1);
			__builtin_memcpy(sh + k * (D + 8u) + d, &pk, sizeof(pk));
		}
	};
	if constexpr (KV_TYPE == KV_TYPE_F16 && (D & 3u) == 0u) {
		/* Cold unaligned F16 fallback: keep rolled so D=256 does not spill VGPRs to scratch. */
#pragma unroll 1
		for (uint32_t i = 0u; i < ITERS; i++)
			stage_pair(i);
	} else {
#pragma unroll
		for (uint32_t i = 0u; i < ITERS; i++)
			stage_pair(i);
	}
}

/* Runtime kv_type (kernel argument, uniform) -> compile-time format specialization of the stager. */
template <uint32_t D, bool TRANSPOSED>
__device__ __forceinline__ void fa_stage_kv_block(_Float16      *sh,
						  const uint8_t *pool,
						  uint32_t       phys,
						  uint32_t       kvh,
						  uint32_t       n_kv_heads,
						  uint32_t       kv_type,
						  uint32_t       row_bytes,
						  uint32_t       n_valid,
						  uint32_t       tid)
{
	if (kv_type == KV_TYPE_F16)
		fa_stage_kv_rows<D, TRANSPOSED, KV_TYPE_F16>(sh, pool, phys, kvh, n_kv_heads, row_bytes,
							     n_valid, tid);
	else if (kv_type == KV_TYPE_Q8_0)
		fa_stage_kv_rows<D, TRANSPOSED, KV_TYPE_Q8_0>(sh, pool, phys, kvh, n_kv_heads, row_bytes,
							      n_valid, tid);
	else if (kv_type == KV_TYPE_Q4_0)
		fa_stage_kv_rows<D, TRANSPOSED, KV_TYPE_Q4_0>(sh, pool, phys, kvh, n_kv_heads, row_bytes,
							      n_valid, tid);
	else
		fa_stage_kv_rows<D, TRANSPOSED, FA_KV_TYPE_NONE>(sh, pool, phys, kvh, n_kv_heads, row_bytes,
								 n_valid, tid);
}

template <uint32_t D>
__device__ __forceinline__ void gqa_attention_paged_flash_impl(const float    *q,
							       const uint8_t  *k_pool,
							       const uint8_t  *v_pool,
							       const uint32_t *block_tables,
							       const float    *gate,
							       float          *out,
							       uint32_t        n_items,
							       uint32_t        n_heads,
							       uint32_t        n_kv_heads,
							       uint32_t        slot_id,
							       uint32_t        pos_base,
							       uint32_t        max_blocks_per_slot,
							       uint32_t        kv_type_k,
							       uint32_t        kv_type_v,
							       uint32_t        k_row_bytes,
							       uint32_t        v_row_bytes,
							       uint32_t        has_output_gate,
							       float           scale)
{
	static_assert(D == 64u || D == 128u || D == 256u, "head_dim must be 64, 128 or 256");
	constexpr uint32_t FA_LD = D + 8u;  /* Q / K tile row stride (elements) */
	constexpr uint32_t N_DT  = D / 16u; /* 16-wide output column tiles      */

	const uint32_t h  = blockIdx.x;
	const uint32_t q0 = blockIdx.y * FA_BR;
	if (h >= n_heads || q0 >= n_items)
		return; /* block-uniform: precedes every barrier */

	__shared__ _Float16 sh_Q[FA_BR * FA_LD] __attribute__((aligned(16)));
	__shared__ _Float16 sh_KV[(D * FA_P_LD > FA_BC * FA_LD) ? (D * FA_P_LD) : (FA_BC * FA_LD)]
		__attribute__((aligned(16)));
	__shared__ _Float16 sh_P[FA_BR * FA_P_LD] __attribute__((aligned(16)));

	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;
	const uint32_t col  = wmma_c_col(lane);

	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
	const uint32_t *slot_bt  = block_tables +
				   static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(max_blocks_per_slot);

	/* Causal extent of this tile: KV blocks 0 .. (q_max >> 4) cover every key any row can see. */
	const uint32_t valid_q = (n_items - q0 < FA_BR) ? (n_items - q0) : FA_BR;
	const uint32_t q_max   = pos_base + q0 + valid_q - 1u;
	const uint32_t n_blk   = (q_max >> KV_BLOCK_SHIFT) + 1u;

	/* Per-wave reach: a wave whose rows all precede a KV block (or that has no valid rows at all)
	 * skips that block's math, which would be an exact no-op (p = 0, alpha = 1); it still takes part
	 * in staging and in every barrier. */
	const uint32_t wave_row0  = wave * 16u;
	const bool     wave_live  = wave_row0 < valid_q;
	const uint32_t wave_q_max = pos_base + q0 +
				    ((wave_row0 + 15u < valid_q - 1u) ? (wave_row0 + 15u) : (valid_q - 1u));
	const uint32_t wave_q_min = pos_base + q0 + wave_row0;

	fa_stage_q_tile<D>(sh_Q, q, q0, n_items, n_heads, h, tid);

	f32x8 o[N_DT];
	float m_reg[8];
	float l_reg[8];
#pragma unroll
	for (uint32_t dt = 0u; dt < N_DT; dt++)
		o[dt] = wmma_zero_acc();
#pragma unroll
	for (uint32_t e = 0u; e < 8u; e++) {
		m_reg[e] = -INFINITY;
		l_reg[e] = 0.0f;
	}

#pragma unroll 1
	for (uint32_t blk_idx = 0u; blk_idx < n_blk; blk_idx++) {
		const uint32_t kv_start = blk_idx << KV_BLOCK_SHIFT;
		const uint32_t phys     = slot_bt[blk_idx];
		const uint32_t n_rows   = (q_max - kv_start < FA_BC - 1u) ? (q_max - kv_start + 1u) : FA_BC;
		const bool     run      = wave_live && (kv_start <= wave_q_max);

		/* 1. K[16 x D] -> sh_KV. The barrier also publishes sh_Q (first iteration) and retires the
		 *    previous iteration's V_t reads, which alias sh_KV. */
		fa_stage_kv_block<D, false>(sh_KV, k_pool, phys, kvh, n_kv_heads, kv_type_k, k_row_bytes,
					    n_rows, tid);
		__syncthreads();

		if (run) {
			/* 2. S[16 x 16] = Q[wave rows, :D] . K^T (FP32 accumulate). */
			f32x8 s = wmma_zero_acc();
#pragma unroll
			for (uint32_t d = 0u; d < D; d += 16u)
				s = wmma_step(wmma_load_a_16x16<f16x8>(sh_Q, FA_LD, wave_row0, d, lane),
					      wmma_load_b_16x16<f16x8>(sh_KV, FA_LD, 0u, d, lane), s);

			/* Only blocks reaching past the wave's first row need the causal / tail mask. */
			const bool masked = (kv_start + (FA_BC - 1u)) > wave_q_min;

			/* 3-4. Mask, then half-wave online softmax entirely in registers. */
#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const uint32_t row = wave_row0 + wmma_c_row(lane, e);
				float sv = s[e] * scale;
				if (masked) {
					const uint32_t t = q0 + row;
					if (kv_start + col > pos_base + t || t >= n_items)
						sv = -INFINITY;
				}
				const float m_blk = fa_halfwave_max(sv);
				const float m_new = fmaxf(m_reg[e], m_blk);
				const float alpha = (l_reg[e] > 0.0f) ? expf(m_reg[e] - m_new) : 0.0f;
				const float p_val = (sv > -1e30f) ? expf(sv - m_new) : 0.0f;
				const float l_blk = fa_halfwave_sum(p_val);
				l_reg[e] = l_reg[e] * alpha + l_blk;
				m_reg[e] = m_new;
#pragma unroll
				for (uint32_t dt = 0u; dt < N_DT; dt++)
					o[dt][e] *= alpha;
				sh_P[row * FA_P_LD + col] = static_cast<_Float16>(p_val);
			}
		}

		/* 5. K reads are done everywhere: restage V transposed over sh_KV. This barrier also
		 *    publishes sh_P to its own wave. */
		__syncthreads();
		fa_stage_kv_block<D, true>(sh_KV, v_pool, phys, kvh, n_kv_heads, kv_type_v, v_row_bytes,
					   n_rows, tid);
		__syncthreads();

		if (run) {
			/* 6. O[16 x D] += P[16 x 16] . V[16 x D], one WMMA per 16-column tile. */
			const f16x8 p_frag = wmma_load_a_16x16<f16x8>(sh_P, FA_P_LD, wave_row0, 0u, lane);
#pragma unroll
			for (uint32_t dt = 0u; dt < N_DT; dt++)
				o[dt] = wmma_step(p_frag,
						  wmma_load_b_16x16<f16x8>(sh_KV, FA_P_LD, dt * 16u, 0u, lane),
						  o[dt]);
		}

		/* The next iteration restages K over V_t: wait until every wave finished reading it. */
		__syncthreads();
	}

	/* Epilogue: normalize by the softmax denominator, apply the optional sigmoid output gate. */
#pragma unroll
	for (uint32_t e = 0u; e < 8u; e++) {
		const uint32_t t = q0 + wave_row0 + wmma_c_row(lane, e);
		if (t >= n_items)
			continue;
		const float    inv_l  = (l_reg[e] > 0.0f) ? (1.0f / l_reg[e]) : 0.0f;
		const uint64_t q_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
					 static_cast<uint64_t>(h)) * static_cast<uint64_t>(D);
#pragma unroll
		for (uint32_t dt = 0u; dt < N_DT; dt++) {
			const uint64_t idx = q_base + static_cast<uint64_t>(dt * 16u + col);
			float val = o[dt][e] * inv_l;
			if (has_output_gate != 0u)
				val *= sigmoid_f32(gate[idx]);
			out[idx] = val;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_flash_d64(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	const float    *gate,
	float          *out,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        has_output_gate,
	float           scale)
{
	gqa_attention_paged_flash_impl<64u>(q, k_pool, v_pool, block_tables, gate, out, n_items, n_heads,
					    n_kv_heads, slot_id, pos_base, max_blocks_per_slot,
					    kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					    has_output_gate, scale);
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_flash_d128(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	const float    *gate,
	float          *out,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        has_output_gate,
	float           scale)
{
	gqa_attention_paged_flash_impl<128u>(q, k_pool, v_pool, block_tables, gate, out, n_items, n_heads,
					     n_kv_heads, slot_id, pos_base, max_blocks_per_slot,
					     kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					     has_output_gate, scale);
}

extern "C" __global__ __launch_bounds__(128) void gqa_attention_paged_flash_d256(
	const float    *q,
	const uint8_t  *k_pool,
	const uint8_t  *v_pool,
	const uint32_t *block_tables,
	const float    *gate,
	float          *out,
	uint32_t        n_items,
	uint32_t        n_heads,
	uint32_t        n_kv_heads,
	uint32_t        slot_id,
	uint32_t        pos_base,
	uint32_t        max_blocks_per_slot,
	uint32_t        kv_type_k,
	uint32_t        kv_type_v,
	uint32_t        k_row_bytes,
	uint32_t        v_row_bytes,
	uint32_t        has_output_gate,
	float           scale)
{
	gqa_attention_paged_flash_impl<256u>(q, k_pool, v_pool, block_tables, gate, out, n_items, n_heads,
					     n_kv_heads, slot_id, pos_base, max_blocks_per_slot,
					     kv_type_k, kv_type_v, k_row_bytes, v_row_bytes,
					     has_output_gate, scale);
}

#endif /* CINDER_HIP_FLASH_ATTN_HIP */
