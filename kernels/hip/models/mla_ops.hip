/*
 * Cinder: engine/kernels/mla_ops.hip
 *
 * DeepSeek-family Multi-head Latent Attention (ArchKind::DeepSeekMla: DeepSeek-V2/V3/R1,
 * GLM-4.7-Flash, Kimi-K2) kernels for AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32),
 * matching the exact contract of the CPU oracle in engine/mla_model.{h,cpp}:
 *
 *   mla_rope_interleaved      RoPE of the positional slice of q heads / the shared k_pe row:
 *                             YaRN frequency table + magnitude, interleaved or NeoX pairs
 *   mla_kv_commit             kv_a RMSNorm of c_kv, then the finished [c_kv | k_pe] row into the
 *                             paged latent KV pool (F16 / Q8_0 / Q4_0) or a contiguous F16 cache
 *   mla_gather_latent         dequantizes latent rows back to FP32 c_kv / k_pe for decompressed prefill
 *   mla_absorb_q_proj         q_abs[h] = W_UK[h]^T q_nope[h] (decode query in the latent space)
 *   mla_decode_splitk_p1/p2   Wave32 Split-K FlashDecoding over the latent rows: a partial pass per
 *                             (item, head, split) and the exact (m, l) merge; RoPE and NoPE
 *   mla_absorb_o_proj         out[h] = W_UV[h] o_lat[h]
 *   mla_prefill_flash         causal FlashAttention over decompressed per-head K / V with
 *                             asymmetric qk_dim != v_dim, one key chunk per launch with a carried
 *                             online-softmax state (RDNA 4 WMMA, shared fragment helpers)
 *   moe_router_noaux_tc       DeepSeek MoE routing: sigmoid + score-correction bias + group-limited
 *                             top-k (noaux_tc) or V2 softmax group-limited greedy
 *   mla_swiglu_limit          silu(min(gate, L)) * clamp(up, -L, L) (shared-expert activation)
 *
 * Weights: W_UK / W_UV are read from ONE dense FP32 matrix [n_heads * (nope + v)][kv_lora]
 * (the dequantized kv_b projection: rows h * (nope + v) .. + nope are W_UK[h], the next v rows
 * W_UV[h]). The same matrix is a plain F32 GEMM weight for the decompressed K / V of prefill.
 *
 * Dependencies: #included by r9700_ops.hip AFTER hip_flash_attn.hip. It consumes (never redefines)
 * KV_TYPE_*, KV_BLOCK_SIZE, KV_BLOCK_SHIFT, kv_pool_row_offset, kv_pack_group32 and kv_load_elem from
 * r9700_ops.hip, FA_BR / FA_BC / FA_P_LD / FA_THREADS / fa_halfwave_max / fa_halfwave_sum from
 * hip_flash_attn.hip, and the WMMA fragment primitives and Wave32 reductions of hip_common.hip /
 * hip_wmma.hip. Wave reductions go exclusively through the hip_common.hip helpers.
 * Zero atomics (PCIe or global): every reduction is a wave32 shuffle or an LDS barrier hand-off.
 *
 * Launch contract (all kernels extern "C", plain scalar / pointer arguments, static LDS only):
 *   mla_rope_interleaved   grid (ceil(n_tokens * n_heads * rope_dim / 2 / 256)), block 256
 *   mla_kv_commit          grid (n_tokens), block 256
 *   mla_gather_latent      grid (n_keys), block 256
 *   mla_absorb_q_proj      grid (n_heads, n_items, ceil(kv_lora / 128)), block 128
 *   mla_decode_splitk_p1   grid (n_heads, n_items, n_splits), block 128 (4 wave32s)
 *   mla_decode_splitk_p2   grid (n_heads, n_items), block 128
 *   mla_absorb_o_proj      grid (n_heads, n_items, ceil(v_dim / 16)), block 128
 *   mla_prefill_flash      grid (n_heads, ceil(n_items / 64)), block 128
 *   moe_router_noaux_tc    grid (n_tokens), block 128
 *   mla_swiglu_limit       grid (ceil(count / 256)), block 256
 *
 * Kernel limits (checked by HipBackend::load_model, defended in-kernel by a block-uniform return):
 *   kv_lora_rank <= MLA_MAX_KVL, rope dim <= MLA_MAX_ROPE, nope <= MLA_MAX_NOPE,
 *   qk head dim and v head dim <= 256 for mla_prefill_flash (larger heads decode through the
 *   absorbed kernels), n_experts <= MLA_ROUTER_MAX_EXPERTS, top_k <= MLA_ROUTER_MAX_TOPK.
 */
#ifndef CINDER_MLA_OPS_HIP
#define CINDER_MLA_OPS_HIP

#include "hip/core/hip_common.hip"

static constexpr uint32_t MLA_MAX_KVL            = 1024u; /* kv_lora_rank */
static constexpr uint32_t MLA_MAX_ROPE           = 128u;  /* positional width of q_pe / k_pe */
static constexpr uint32_t MLA_MAX_NOPE           = 512u;  /* q_nope width staged in LDS by mla_absorb_q_proj */
static constexpr uint32_t MLA_MAX_ROW            = MLA_MAX_KVL + MLA_MAX_ROPE; /* one [c_kv | k_pe] row */
static constexpr uint32_t MLA_KVL_REGS           = MLA_MAX_KVL / 32u;  /* per-lane c_kv elements (Wave32) */
static constexpr uint32_t MLA_ROPE_REGS          = MLA_MAX_ROPE / 32u; /* per-lane k_pe elements */
static constexpr uint32_t MLA_FA_MAX_DQ          = 256u;  /* padded q / k head dim of mla_prefill_flash */
static constexpr uint32_t MLA_FA_MAX_DV          = 256u;  /* padded v head dim of mla_prefill_flash */
static constexpr uint32_t MLA_FA_LDQ             = MLA_FA_MAX_DQ + 8u; /* Q / K tile row stride (elements) */
static constexpr uint32_t MLA_FA_MAX_DT          = MLA_FA_MAX_DV / 16u;
static constexpr uint32_t MLA_ROUTER_MAX_EXPERTS = 1024u;
static constexpr uint32_t MLA_ROUTER_MAX_GROUPS  = 128u;
static constexpr uint32_t MLA_ROUTER_MAX_TOPK    = 64u;

static_assert(MLA_FA_MAX_DQ % 16u == 0u && MLA_FA_MAX_DV % 16u == 0u,
	      "mla_prefill_flash tiles are whole WMMA fragments");

/* -------------------------------------------------------------------------- */
/* mla_rope_interleaved                                                        */
/* -------------------------------------------------------------------------- */

/*
 * Rotate the positional slice of n_tokens x n_heads vectors in place. Vector (t, h) starts at
 * vec + t * row_stride + h * head_stride; its rope slice is [rope_offset, rope_offset + rope_dim).
 * Pair i (i < rope_dim / 2) turns by angle pos * inv_freq[i] and, scaled by mscale, rotates
 * (2i, 2i + 1) (interleaved) or (i, i + rope_dim / 2) (neox != 0), exactly mla_apply_rope().
 * Token t sits at position positions[t] (is_batched) or pos_base + t.
 */
extern "C" __global__ __launch_bounds__(256) void mla_rope_interleaved(float          *vec,
								       const float    *inv_freq,
								       const uint32_t *positions,
								       uint32_t        n_tokens,
								       uint32_t        n_heads,
								       uint32_t        row_stride,
								       uint32_t        head_stride,
								       uint32_t        rope_offset,
								       uint32_t        rope_dim,
								       uint32_t        pos_base,
								       uint32_t        is_batched,
								       float           mscale,
								       uint32_t        neox)
{
	const uint32_t half_r = rope_dim >> 1;
	const uint64_t gid    = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
				static_cast<uint64_t>(threadIdx.x);
	const uint64_t total  = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(n_heads) *
				static_cast<uint64_t>(half_r);
	if (half_r == 0u || gid >= total)
		return;

	const uint32_t i  = static_cast<uint32_t>(gid % half_r);
	const uint64_t th = gid / half_r;
	const uint32_t t  = static_cast<uint32_t>(th / n_heads);
	const uint32_t h  = static_cast<uint32_t>(th % n_heads);

	const uint32_t pos = (is_batched != 0u) ? positions[t] : (pos_base + t);
	const float    ang = static_cast<float>(pos) * inv_freq[i];
	const float    c   = cosf(ang) * mscale;
	const float    s   = sinf(ang) * mscale;

	float *base = vec + static_cast<uint64_t>(t) * static_cast<uint64_t>(row_stride) +
		      static_cast<uint64_t>(h) * static_cast<uint64_t>(head_stride) + rope_offset;
	const uint32_t i0 = (neox != 0u) ? i : (2u * i);
	const uint32_t i1 = (neox != 0u) ? (i + half_r) : (2u * i + 1u);
	const float    x0 = base[i0];
	const float    x1 = base[i1];
	base[i0] = x0 * c - x1 * s;
	base[i1] = x0 * s + x1 * c;
}

/* -------------------------------------------------------------------------- */
/* Latent row addressing                                                       */
/* -------------------------------------------------------------------------- */

/*
 * Start of the 16-token block `blk` of one slot's latent cache: the paged pool block that
 * slot_bt[blk] names, or the blk-th 16-row stripe of a contiguous cache (the slot-0 MTP cache).
 */
__device__ __forceinline__ const uint8_t *mla_latent_block(const uint8_t  *k_pool,
							   const uint32_t *slot_bt,
							   uint32_t        blk,
							   uint32_t        k_row_bytes,
							   uint32_t        contiguous)
{
	if (contiguous != 0u) {
		return k_pool + static_cast<uint64_t>(blk) * static_cast<uint64_t>(KV_BLOCK_SIZE) *
				static_cast<uint64_t>(k_row_bytes);
	}
	return k_pool + kv_pool_row_offset(slot_bt[blk], 0u, 0u, 1u, k_row_bytes);
}

/* -------------------------------------------------------------------------- */
/* mla_kv_commit                                                               */
/* -------------------------------------------------------------------------- */

/*
 * Finish and store one compressed KV row per token. kv_raw row t holds kv_lora raw c_kv values
 * followed by rope_dim already-rotated k_pe values (mla_rope_interleaved ran on them); the stored
 * row is [rmsnorm(c_kv, norm_w), k_pe]. Destination: paged pool slot (slot_ids[t] / slot_id) at
 * position positions[t] / pos_base + t, or, when contiguous != 0, row pos of a flat F16 cache
 * (kv_type F16 and k_row_bytes = 2 * (kv_lora + rope_dim)). F16 stores every element; Q8_0 / Q4_0
 * pack 32-element groups (the host guarantees (kv_lora + rope_dim) % 32 == 0 for those).
 */
extern "C" __global__ __launch_bounds__(256) void mla_kv_commit(const float    *kv_raw,
								const float    *norm_w,
								uint8_t        *k_pool,
								const uint32_t *block_tables,
								const uint32_t *slot_ids,
								const uint32_t *positions,
								uint32_t        n_tokens,
								uint32_t        kv_lora,
								uint32_t        rope_dim,
								uint32_t        raw_stride,
								uint32_t        slot_id,
								uint32_t        pos_base,
								uint32_t        max_blocks_per_slot,
								uint32_t        kv_type,
								uint32_t        k_row_bytes,
								uint32_t        is_batched,
								uint32_t        contiguous,
								float           eps)
{
	const uint32_t tok = blockIdx.x;
	if (tok >= n_tokens || kv_lora == 0u || kv_lora > MLA_MAX_KVL || rope_dim > MLA_MAX_ROPE)
		return;

	const uint32_t tid       = threadIdx.x;
	const uint32_t tg_size   = blockDim.x;
	const uint32_t warp      = tid >> 5;
	const uint32_t lane      = tid & 31u;
	const uint32_t n_warps   = tg_size >> 5;
	const uint32_t row_elems = kv_lora + rope_dim;

	__shared__ float sh_row[MLA_MAX_ROW];
	__shared__ float sh_red[32];

	const float *raw = kv_raw + static_cast<uint64_t>(tok) * static_cast<uint64_t>(raw_stride);

	float ss = 0.0f;
	for (uint32_t i = tid; i < kv_lora; i += tg_size) {
		const float v = raw[i];
		ss = fmaf(v, v, ss);
	}
	ss = wave32_sum(ss);
	if (lane == 0u)
		sh_red[warp] = ss;
	__syncthreads();
	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
		v = wave32_sum(v);
		if (lane == 0u)
			sh_red[0] = rsqrtf(v / static_cast<float>(kv_lora) + eps);
	}
	__syncthreads();

	const float inv = sh_red[0];
	for (uint32_t i = tid; i < kv_lora; i += tg_size)
		sh_row[i] = raw[i] * inv * norm_w[i];
	for (uint32_t i = tid; i < rope_dim; i += tg_size)
		sh_row[kv_lora + i] = raw[kv_lora + i];
	__syncthreads();

	const uint32_t sid = (is_batched != 0u) ? slot_ids[tok] : slot_id;
	const uint32_t pos = (is_batched != 0u) ? positions[tok] : (pos_base + tok);
	uint8_t       *dst = nullptr;
	if (contiguous != 0u) {
		dst = k_pool + static_cast<uint64_t>(pos) * static_cast<uint64_t>(k_row_bytes);
	} else {
		const uint32_t phys = block_tables[static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot) +
						   static_cast<uint64_t>(pos >> KV_BLOCK_SHIFT)];
		dst = k_pool + kv_pool_row_offset(phys, 0u, pos & (KV_BLOCK_SIZE - 1u), 1u, k_row_bytes);
	}

	if (kv_type == KV_TYPE_F16) {
		for (uint32_t i = tid; i < row_elems; i += tg_size)
			write_u16_le(dst + static_cast<uint64_t>(i) * 2ull, f32_to_f16_bits(sh_row[i]));
		return;
	}
	if (kv_type == KV_TYPE_BF16) {
		for (uint32_t i = tid; i < row_elems; i += tg_size)
			write_u16_le(dst + static_cast<uint64_t>(i) * 2ull, f32_to_bf16_bits(sh_row[i]));
		return;
	}
	if (kv_type == KV_TYPE_F8_E4M3) {
		for (uint32_t i = tid; i < row_elems; i += tg_size)
			dst[i] = kv_f32_to_fp8_e4m3fn(sh_row[i]);
		return;
	}
	const uint64_t grp_bytes = static_cast<uint64_t>(kv_group_bytes(kv_type));
	for (uint32_t g = tid; g < (row_elems >> 5); g += tg_size)
		kv_pack_group32(kv_type, sh_row + g * 32u, dst + static_cast<uint64_t>(g) * grp_bytes);
}

/* -------------------------------------------------------------------------- */
/* mla_gather_latent                                                           */
/* -------------------------------------------------------------------------- */

/*
 * Dequantize latent rows [key_start, key_start + n_keys) of one slot (or of the contiguous F16
 * cache) to FP32: ckv_out[key][kv_lora] and kpe_out[key][rope_dim]. Feeds the decompressed prefill:
 * attention runs over exactly the (F16 / Q8_0 / Q4_0 rounded) rows decode will read.
 */
extern "C" __global__ __launch_bounds__(256) void mla_gather_latent(const uint8_t  *k_pool,
								    const uint32_t *block_tables,
								    float          *ckv_out,
								    float          *kpe_out,
								    uint32_t        n_keys,
								    uint32_t        key_start,
								    uint32_t        kv_lora,
								    uint32_t        rope_dim,
								    uint32_t        slot_id,
								    uint32_t        max_blocks_per_slot,
								    uint32_t        kv_type,
								    uint32_t        k_row_bytes,
								    uint32_t        contiguous)
{
	const uint32_t key = blockIdx.x;
	if (key >= n_keys)
		return;

	const uint32_t  pos     = key_start + key;
	const uint32_t *slot_bt = block_tables +
				  static_cast<uint64_t>(slot_id) * static_cast<uint64_t>(max_blocks_per_slot);
	const uint8_t  *row     = mla_latent_block(k_pool, slot_bt, pos >> KV_BLOCK_SHIFT, k_row_bytes, contiguous) +
				  static_cast<uint64_t>(pos & (KV_BLOCK_SIZE - 1u)) * static_cast<uint64_t>(k_row_bytes);

	const uint32_t row_elems = kv_lora + rope_dim;
	if (kv_type_is_rotated(kv_type) && ((row_elems & 31u) == 0u)) {
		const uint32_t tid      = threadIdx.x;
		const uint32_t warp     = tid >> 5;
		const uint32_t lane     = tid & 31u;
		const uint32_t n_warps  = blockDim.x >> 5;
		const uint32_t n_groups = row_elems >> 5;
		for (uint32_t g = warp; g < n_groups; g += n_warps) {
			const uint32_t d = (g << 5) + lane;
			float v = kv_load_elem(kv_type, row, d);
			v = kv_rht32_inverse_wave(v, lane);
			if (d < kv_lora)
				ckv_out[static_cast<uint64_t>(key) * static_cast<uint64_t>(kv_lora) + d] = v;
			else
				kpe_out[static_cast<uint64_t>(key) * static_cast<uint64_t>(rope_dim) + (d - kv_lora)] = v;
		}
		return;
	}
	for (uint32_t d = threadIdx.x; d < row_elems; d += blockDim.x) {
		const float v = kv_load_elem(kv_type, row, d);
		if (d < kv_lora)
			ckv_out[static_cast<uint64_t>(key) * static_cast<uint64_t>(kv_lora) + d] = v;
		else
			kpe_out[static_cast<uint64_t>(key) * static_cast<uint64_t>(rope_dim) + (d - kv_lora)] = v;
	}
}

/* -------------------------------------------------------------------------- */
/* mla_absorb_q_proj / mla_absorb_o_proj                                       */
/* -------------------------------------------------------------------------- */

/*
 * q_abs[t][h][j] = sum_i W_UK[h][i][j] * q[t][h][i], i < nope (q_nope is the head's first nope
 * entries; q rows are [n_heads][q_dim]). W_UK[h][i] is row h * (nope + v_dim) + i of w_kv_b.
 * One thread per output column j; the workgroup stages q_nope in LDS and reads W rows coalesced.
 */
extern "C" __global__ __launch_bounds__(128) void mla_absorb_q_proj(const float *q,
								    const float *w_kv_b,
								    float       *q_abs,
								    uint32_t     n_items,
								    uint32_t     n_heads,
								    uint32_t     nope,
								    uint32_t     v_dim,
								    uint32_t     kv_lora,
								    uint32_t     q_dim)
{
	const uint32_t h  = blockIdx.x;
	const uint32_t t  = blockIdx.y;
	const uint32_t j  = blockIdx.z * blockDim.x + threadIdx.x;
	if (h >= n_heads || t >= n_items || nope > MLA_MAX_NOPE)
		return;

	__shared__ float sh_q[MLA_MAX_NOPE];
	const float *qh = q + (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
				     static_cast<uint64_t>(q_dim);
	for (uint32_t i = threadIdx.x; i < nope; i += blockDim.x)
		sh_q[i] = qh[i];
	__syncthreads();

	if (j >= kv_lora)
		return;
	const float *w = w_kv_b + static_cast<uint64_t>(h) * static_cast<uint64_t>(nope + v_dim) *
					  static_cast<uint64_t>(kv_lora) + j;
	float acc = 0.0f;
	for (uint32_t i = 0u; i < nope; i++)
		acc = fmaf(w[static_cast<uint64_t>(i) * static_cast<uint64_t>(kv_lora)], sh_q[i], acc);
	q_abs[(static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) * static_cast<uint64_t>(kv_lora) + j] = acc;
}

/*
 * out[t][h][r] = sum_j W_UV[h][r][j] * o_lat[t][h][j]. W_UV[h][r] is row h * (nope + v_dim) + nope + r
 * of w_kv_b. Each wave32 owns 4 output rows of its workgroup's 16; lanes stride the contraction.
 */
extern "C" __global__ __launch_bounds__(128) void mla_absorb_o_proj(const float *o_lat,
								    const float *w_kv_b,
								    float       *out,
								    uint32_t     n_items,
								    uint32_t     n_heads,
								    uint32_t     nope,
								    uint32_t     v_dim,
								    uint32_t     kv_lora)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items || kv_lora > MLA_MAX_KVL)
		return;

	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;

	__shared__ float sh_o[MLA_MAX_KVL];
	const float *ol = o_lat + (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
				      static_cast<uint64_t>(kv_lora);
	for (uint32_t j = tid; j < kv_lora; j += blockDim.x)
		sh_o[j] = ol[j];
	__syncthreads();

	const uint64_t w_head = static_cast<uint64_t>(h) * static_cast<uint64_t>(nope + v_dim) +
				static_cast<uint64_t>(nope);
	for (uint32_t k = 0u; k < 4u; k++) {
		const uint32_t r = blockIdx.z * 16u + warp * 4u + k;
		if (r >= v_dim)
			break; /* wave-uniform: r depends on blockIdx / warp only */
		const float *w   = w_kv_b + (w_head + r) * static_cast<uint64_t>(kv_lora);
		float        acc = 0.0f;
		for (uint32_t j = lane; j < kv_lora; j += 32u)
			acc = fmaf(w[j], sh_o[j], acc);
		acc = wave32_sum(acc);
		if (lane == 0u)
			out[(static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) * static_cast<uint64_t>(v_dim) + r] = acc;
	}
}

/* -------------------------------------------------------------------------- */
/* mla_decode_splitk_p1 / p2: absorbed Split-K FlashDecoding over latent rows   */
/* -------------------------------------------------------------------------- */

/*
 * One (head h, item t, split) partial of absorbed attention over the first seq_len latent rows of
 * a slot (item t sees seq_len = positions[t] + 1, or pos_base + t + 1 unbatched):
 *     s_k  = scale * (q_abs . c_kv[k] + q_pe . k_pe[k])        (q_pe = q row [q_pe_off, + rope_dim))
 *     o    = sum_k softmax(s)_k c_kv[k]                         (latent output, W_UV applied later)
 * A split covers whole 16-row blocks; the 4 waves of the workgroup take interleaved rows, keep
 * their online-softmax state (m, l, o) in registers (lane holds c_kv elements j = lane + 32 r) and
 * merge in LDS. Writes the NORMALIZED partial o_s and (m_s, l_s) for mla_decode_splitk_p2; a split
 * past the last block writes the empty pair (m = -inf, l = 0) that p2 skips.
 */
extern "C" __global__ __launch_bounds__(128) void mla_decode_splitk_p1(const float    *q_abs,
								       const float    *q,
								       const uint8_t  *k_pool,
								       const uint32_t *block_tables,
								       float          *splitk_o,
								       float          *splitk_ml,
								       const uint32_t *slot_ids,
								       const uint32_t *positions,
								       uint32_t        n_items,
								       uint32_t        n_heads,
								       uint32_t        kv_lora,
								       uint32_t        rope_dim,
								       uint32_t        q_dim,
								       uint32_t        q_pe_off,
								       uint32_t        slot_id,
								       uint32_t        pos_base,
								       uint32_t        max_blocks_per_slot,
								       uint32_t        kv_type,
								       uint32_t        k_row_bytes,
								       uint32_t        is_batched,
								       uint32_t        contiguous,
								       uint32_t        n_splits,
								       float           scale)
{
	const uint32_t h     = blockIdx.x;
	const uint32_t t     = blockIdx.y;
	const uint32_t split = blockIdx.z;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 32u || split >= n_splits ||
	    kv_lora == 0u || kv_lora > MLA_MAX_KVL || rope_dim > MLA_MAX_ROPE)
		return;

	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;

	__shared__ float sh_o[4u * MLA_MAX_KVL];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];

	const uint32_t sid     = (is_batched != 0u) ? slot_ids[t] : slot_id;
	const uint32_t seq_len = (is_batched != 0u) ? (positions[t] + 1u) : (pos_base + t + 1u);

	const uint32_t total_blks     = (seq_len + KV_BLOCK_SIZE - 1u) >> KV_BLOCK_SHIFT;
	const uint32_t blks_per_split = (total_blks + n_splits - 1u) / n_splits;
	const uint32_t b0             = split * blks_per_split;
	const uint32_t b1             = (b0 + blks_per_split < total_blks) ? (b0 + blks_per_split) : total_blks;

	const uint64_t ml_idx = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
				static_cast<uint64_t>(n_splits) + split;

	if (b0 >= total_blks) {
		if (tid == 0u) {
			splitk_ml[ml_idx * 2ull]        = -INFINITY;
			splitk_ml[ml_idx * 2ull + 1ull] = 0.0f;
		}
		return;
	}

	const uint32_t  n_kr    = (kv_lora + 31u) >> 5;
	const float    *qa_row  = q_abs + (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
					  static_cast<uint64_t>(kv_lora);
	const float    *qp_row  = q + (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
				      static_cast<uint64_t>(q_dim) + q_pe_off;
	const uint32_t *slot_bt = block_tables +
				  static_cast<uint64_t>(sid) * static_cast<uint64_t>(max_blocks_per_slot);

	float qa[MLA_KVL_REGS];
	float o[MLA_KVL_REGS];
	float qp[MLA_ROPE_REGS];
#pragma unroll
	for (uint32_t r = 0u; r < MLA_KVL_REGS; r++) {
		const uint32_t j = lane + 32u * r;
		qa[r] = (j < kv_lora) ? qa_row[j] : 0.0f;
		o[r]  = 0.0f;
	}
#pragma unroll
	for (uint32_t r = 0u; r < MLA_ROPE_REGS; r++) {
		const uint32_t i = lane + 32u * r;
		qp[r] = (i < rope_dim) ? qp_row[i] : 0.0f;
	}
	if (kv_type_is_rotated(kv_type) && ((kv_lora & 31u) == 0u) && ((rope_dim & 31u) == 0u)) {
#pragma unroll
		for (uint32_t r = 0u; r < MLA_KVL_REGS; r++) {
			if (r < n_kr)
				qa[r] = kv_rht32_forward_wave(qa[r], lane);
		}
		const uint32_t n_rr = rope_dim >> 5;
#pragma unroll
		for (uint32_t r = 0u; r < MLA_ROPE_REGS; r++) {
			if (r < n_rr)
				qp[r] = kv_rht32_forward_wave(qp[r], lane);
		}
	}

	float m_sg = -INFINITY;
	float l_sg = 0.0f;
	for (uint32_t b = b0; b < b1; b++) {
		const uint8_t *blk     = mla_latent_block(k_pool, slot_bt, b, k_row_bytes, contiguous);
		const uint32_t rem     = seq_len - (b << KV_BLOCK_SHIFT);
		const uint32_t blk_len = (rem < KV_BLOCK_SIZE) ? rem : KV_BLOCK_SIZE;

		for (uint32_t off = warp; off < blk_len; off += 4u) {
			const uint8_t *row = blk + static_cast<uint64_t>(off) * static_cast<uint64_t>(k_row_bytes);

			float ck[MLA_KVL_REGS];
			float dot = 0.0f;
#pragma unroll
			for (uint32_t r = 0u; r < MLA_KVL_REGS; r++) {
				const uint32_t j = lane + 32u * r;
				ck[r] = (j < kv_lora) ? kv_load_elem(kv_type, row, j) : 0.0f;
				dot   = fmaf(qa[r], ck[r], dot);
			}
#pragma unroll
			for (uint32_t r = 0u; r < MLA_ROPE_REGS; r++) {
				const uint32_t i = lane + 32u * r;
				if (i < rope_dim)
					dot = fmaf(qp[r], kv_load_elem(kv_type, row, kv_lora + i), dot);
			}
			const float sc = warp_sum_32(dot) * scale;

			const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
			const float w     = expf(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;
#pragma unroll
			for (uint32_t r = 0u; r < MLA_KVL_REGS; r++)
				o[r] = fmaf(w, ck[r], o[r] * alpha);
		}
	}

	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
#pragma unroll
	for (uint32_t r = 0u; r < MLA_KVL_REGS; r++) {
		const uint32_t j = lane + 32u * r;
		if (r < n_kr && j < kv_lora)
			sh_o[warp * kv_lora + j] = o[r];
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint32_t k = 0u; k < 4u; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m   = true;
		}
	}
	float l_global = 0.0f;
	float sg_scale[4];
	for (uint32_t k = 0u; k < 4u; k++) {
		if (sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale[k]   = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}

	if (tid == 0u) {
		splitk_ml[ml_idx * 2ull]        = have_m ? m_global : -INFINITY;
		splitk_ml[ml_idx * 2ull + 1ull] = l_global;
	}

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	float *o_dst = splitk_o + ml_idx * static_cast<uint64_t>(kv_lora);
	for (uint32_t j = tid; j < kv_lora; j += blockDim.x) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < 4u; k++)
			acc = fmaf(sh_o[k * kv_lora + j], sg_scale[k], acc);
		o_dst[j] = acc * inv_l;
	}
}

/*
 * Merge the n_splits normalized partials of (item t, head h): with M = max m_s over non-empty splits
 * and w_s = l_s * exp(m_s - M), o_lat = sum_s w_s o_s / sum_s w_s. Empty splits (l == 0) are skipped.
 */
extern "C" __global__ __launch_bounds__(128) void mla_decode_splitk_p2(const float *splitk_o,
								       const float *splitk_ml,
								       float       *o_lat,
								       uint32_t     n_items,
								       uint32_t     n_heads,
								       uint32_t     kv_lora,
								       uint32_t     n_splits,
								       uint32_t     kv_type)
{
	const uint32_t h = blockIdx.x;
	const uint32_t t = blockIdx.y;
	if (h >= n_heads || t >= n_items || n_splits == 0u || n_splits > 32u)
		return;

	const uint32_t tid     = threadIdx.x;
	const uint32_t lane    = tid & 31u;
	const uint32_t tg_size = blockDim.x;
	const uint32_t ns      = n_splits;

	__shared__ float sh_m[32];
	__shared__ float sh_l[32];
	__shared__ float sh_w[32];

	const uint64_t ml_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
				 static_cast<uint64_t>(n_splits);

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
				have_m   = true;
			}
		}
		float l_sum = 0.0f;
		for (uint32_t s = 0u; s < ns; s++) {
			if (sh_l[s] > 0.0f) {
				const float w = sh_l[s] * expf(sh_m[s] - m_global);
				sh_w[s]       = w;
				l_sum += w;
			} else {
				sh_w[s] = 0.0f;
			}
		}
		sh_l[0] = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
	}
	__syncthreads();

	const float    inv_l  = sh_l[0];
	const bool     rot    = kv_type_is_rotated(kv_type) && ((kv_lora & 31u) == 0u);
	const uint64_t o_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) *
				static_cast<uint64_t>(kv_lora);
	for (uint32_t j = tid; j < kv_lora; j += tg_size) {
		float acc = 0.0f;
		for (uint32_t s = 0u; s < ns; s++) {
			const float w = sh_w[s];
			if (w > 0.0f)
				acc = fmaf(splitk_o[(ml_base + static_cast<uint64_t>(s)) * static_cast<uint64_t>(kv_lora) + j],
					   w, acc);
		}
		float val = acc * inv_l;
		if (rot)
			val = kv_rht32_inverse_wave(val, lane);
		o_lat[o_base + j] = val;
	}
}

/* -------------------------------------------------------------------------- */
/* mla_prefill_flash                                                           */
/* -------------------------------------------------------------------------- */

/*
 * Causal FlashAttention over the DEcompressed keys / values of one key chunk, per head:
 *     score(t, k) = scale * (q_nope[t] . k_nope[k] + q_pe[t] . k_pe[k]),  k <= pos_base + t
 *     out[t]      = sum_k softmax(score)_k v[k]
 * q is [n_items][n_heads][q_dim = nope + rope_dim]; kvb is [n_keys][n_heads][nope + v_dim] (the
 * k_nope | v rows kv_b @ c_kv produced for this chunk); kpe is [n_keys][rope_dim] (the shared RoPE
 * key, identical for every head). q_dim and v_dim need not match and need not be multiples of 16:
 * both are zero-padded to whole WMMA fragments in LDS (up to MLA_FA_MAX_DQ / MLA_FA_MAX_DV).
 *
 * Key chunk: keys [key_start, key_start + n_keys) (absolute positions, key_start a multiple of 16),
 * so the K / V working set is bounded whatever the context length. The online-softmax state is
 * carried across the launches of one attention call in `out` (unnormalized O) and `ml` (m, l):
 * is_first starts it fresh, is_last divides by l and writes the final, normalized out. Query t sits
 * at absolute position pos_base + t and sees keys <= pos_base + t.
 *
 * Numerics: FP16 Q / K / V / P operands on v_wmma_f32_16x16x16_f16 with FP32 accumulation; the
 * online softmax statistics, the O accumulator and the epilogue stay FP32 (as the GQA flash kernels).
 * Tile geometry, LDS layout and fragment mapping are those of gqa_attention_paged_flash_impl:
 *   sh_Q [64 x (256 + 8)]   Q tile, resident for the whole sweep
 *   sh_KV[max(16 x (256 + 8), 256 x 20)]   aliased: K tile [16][dq_pad], then V transposed V_t[dv_pad][20]
 *   sh_P [64 x 20]          softmax probabilities of the current key block (wave-private rows)
 */
extern "C" __global__ __launch_bounds__(128) void mla_prefill_flash(const float *q,
								    const float *kvb,
								    const float *kpe,
								    float       *out,
								    float       *ml,
								    uint32_t     n_items,
								    uint32_t     n_heads,
								    uint32_t     nope,
								    uint32_t     rope_dim,
								    uint32_t     v_dim,
								    uint32_t     pos_base,
								    uint32_t     key_start,
								    uint32_t     n_keys,
								    uint32_t     is_first,
								    uint32_t     is_last,
								    float        scale)
{
	const uint32_t h  = blockIdx.x;
	const uint32_t q0 = blockIdx.y * FA_BR;
	if (h >= n_heads || q0 >= n_items)
		return; /* block-uniform: precedes every barrier */

	const uint32_t dq     = nope + rope_dim;
	const uint32_t dq_pad = (dq + 15u) & ~15u;
	const uint32_t dv_pad = (v_dim + 15u) & ~15u;
	if (dq == 0u || v_dim == 0u || dq_pad > MLA_FA_MAX_DQ || dv_pad > MLA_FA_MAX_DV)
		return; /* block-uniform */
	const uint32_t n_dt  = dv_pad >> 4;
	const uint32_t kv_ld = nope + v_dim; /* floats per (key, head) of kvb */

	__shared__ gpu_f16 sh_Q[FA_BR * MLA_FA_LDQ] __attribute__((aligned(16)));
	__shared__ gpu_f16 sh_KV[(MLA_FA_MAX_DV * FA_P_LD > FA_BC * MLA_FA_LDQ) ? (MLA_FA_MAX_DV * FA_P_LD)
										 : (FA_BC * MLA_FA_LDQ)]
		__attribute__((aligned(16)));
	__shared__ gpu_f16 sh_P[FA_BR * FA_P_LD] __attribute__((aligned(16)));

	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;

	/* Causal extent of this tile inside the chunk: key blocks 0 .. n_blk - 1 hold every key any row can see. */
	const uint32_t valid_q = (n_items - q0 < FA_BR) ? (n_items - q0) : FA_BR;
	const uint32_t q_max   = pos_base + q0 + valid_q - 1u;
	uint32_t       n_blk   = 0u;
	if (n_keys > 0u && q_max >= key_start) {
		const uint32_t blk_by_causal = ((q_max - key_start) >> KV_BLOCK_SHIFT) + 1u;
		const uint32_t blk_by_chunk  = (n_keys + FA_BC - 1u) >> KV_BLOCK_SHIFT;
		n_blk = (blk_by_causal < blk_by_chunk) ? blk_by_causal : blk_by_chunk;
	}

	/* Per-wave reach: a wave whose rows all precede a key block (or has no valid rows) skips that block's math,
	 * an exact no-op (p = 0, alpha = 1); it still takes part in staging and in every barrier. */
	const uint32_t wave_row0  = wave * 16u;
	const bool     wave_live  = wave_row0 < valid_q;
	const uint32_t wave_q_max = pos_base + q0 +
				    ((wave_row0 + 15u < valid_q - 1u) ? (wave_row0 + 15u) : (valid_q - 1u));
	const uint32_t wave_q_min = pos_base + q0 + wave_row0;

	/* Q tile: sh_Q[r][d] = Q[q0 + r, h, d], zero for rows past n_items and for the padding columns. */
	for (uint32_t i = tid; i < FA_BR * dq_pad; i += FA_THREADS) {
		const uint32_t r = i / dq_pad;
		const uint32_t d = i - r * dq_pad;
		const uint32_t t = q0 + r;
		float          v = 0.0f;
		if (t < n_items && d < dq)
			v = q[(static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h) * static_cast<uint64_t>(dq) + d];
		sh_Q[r * MLA_FA_LDQ + d] = gpu_f16_from_f32(v);
	}

	/* Running state: fresh, or the carried (m, l, O) of the previous key chunk. */
	f32x8 o[MLA_FA_MAX_DT];
	float m_reg[8];
	float l_reg[8];
#pragma unroll
	for (uint32_t dt = 0u; dt < MLA_FA_MAX_DT; dt++)
		o[dt] = wmma_zero_acc();
#pragma unroll
	for (uint32_t e = 0u; e < 8u; e++) {
		m_reg[e] = -INFINITY;
		l_reg[e] = 0.0f;
	}
	if (is_first == 0u) {
#pragma unroll
		for (uint32_t e = 0u; e < 8u; e++) {
			const uint32_t t = q0 + wave_row0 + wmma_c_row(lane, e);
			if (t >= n_items)
				continue;
			const uint64_t row = static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h;
			m_reg[e] = ml[row * 2ull];
			l_reg[e] = ml[row * 2ull + 1ull];
#pragma unroll
			for (uint32_t dt = 0u; dt < MLA_FA_MAX_DT; dt++) {
				const uint32_t d = dt * 16u + wmma_c_col(lane, e);
				if (dt < n_dt && d < v_dim)
					o[dt][e] = out[row * static_cast<uint64_t>(v_dim) + d];
			}
		}
	}

#pragma unroll 1
	for (uint32_t blk_idx = 0u; blk_idx < n_blk; blk_idx++) {
		const uint32_t blk_off = blk_idx << KV_BLOCK_SHIFT;
		const uint32_t kv_abs  = key_start + blk_off;
		uint32_t       n_rows  = n_keys - blk_off;
		n_rows = (n_rows < FA_BC) ? n_rows : FA_BC;
		n_rows = (n_rows < q_max - kv_abs + 1u) ? n_rows : (q_max - kv_abs + 1u);
		const bool run = wave_live && (kv_abs <= wave_q_max);

		/* 1. K[16 x dq_pad] -> sh_KV (rows >= n_rows zero-filled). The barrier also publishes sh_Q (first
		 *    iteration) and retires the previous iteration's V_t reads, which alias sh_KV. */
		for (uint32_t i = tid; i < FA_BC * dq_pad; i += FA_THREADS) {
			const uint32_t k = i / dq_pad;
			const uint32_t d = i - k * dq_pad;
			float          v = 0.0f;
			if (k < n_rows && d < dq) {
				const uint64_t key = static_cast<uint64_t>(blk_off) + k;
				v = (d < nope) ? kvb[(key * static_cast<uint64_t>(n_heads) + h) * static_cast<uint64_t>(kv_ld) + d]
					       : kpe[key * static_cast<uint64_t>(rope_dim) + (d - nope)];
			}
			sh_KV[k * MLA_FA_LDQ + d] = gpu_f16_from_f32(v);
		}
		__syncthreads();

		if (run) {
			/* 2. S[16 x 16] = Q[wave rows, :dq_pad] . K^T (FP32 accumulate). */
			f32x8 s = wmma_zero_acc();
			for (uint32_t d = 0u; d < dq_pad; d += 16u)
				s = wmma_step(wmma_load_a_16x16<f16x8>(sh_Q, MLA_FA_LDQ, wave_row0, d, lane),
					      wmma_load_b_16x16<f16x8>(sh_KV, MLA_FA_LDQ, 0u, d, lane), s);

			/* Blocks reaching past the wave's first row, or the end of the chunk, need the mask. */
			const bool masked = ((kv_abs + (FA_BC - 1u)) > wave_q_min) || (n_rows < FA_BC);

			/* 3-4. Mask, then warp-row online softmax entirely in registers. */
			f32x8 sv;
#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const uint32_t row = wave_row0 + wmma_c_row(lane, e);
				const uint32_t col = wmma_c_col(lane, e);
				float          v   = s[e] * scale;
				if (masked) {
					const uint32_t t = q0 + row;
					if (col >= n_rows || kv_abs + col > pos_base + t || t >= n_items)
						v = -INFINITY;
				}
				sv[e] = v;
			}
			wmma_flash_softmax_16x16<MLA_FA_MAX_DT>(sv, m_reg, l_reg, o, n_dt,
								sh_P + wave_row0 * FA_P_LD, FA_P_LD, lane);
		}

		/* 5. K reads are done everywhere: restage V transposed over sh_KV. This barrier also publishes sh_P to
		 *    its own wave. */
		__syncthreads();
		for (uint32_t i = tid; i < FA_BC * dv_pad; i += FA_THREADS) {
			const uint32_t k = i / dv_pad;
			const uint32_t d = i - k * dv_pad;
			float          v = 0.0f;
			if (k < n_rows && d < v_dim) {
				const uint64_t key = static_cast<uint64_t>(blk_off) + k;
				v = kvb[(key * static_cast<uint64_t>(n_heads) + h) * static_cast<uint64_t>(kv_ld) + nope + d];
			}
			sh_KV[d * FA_P_LD + k] = gpu_f16_from_f32(v);
		}
		__syncthreads();

		if (run) {
			/* 6. O[16 x dv_pad] += P[16 x 16] . V[16 x dv_pad], one WMMA per 16-column tile. */
			const f16x8 p_frag = wmma_load_a_16x16<f16x8>(sh_P, FA_P_LD, wave_row0, 0u, lane);
#pragma unroll
			for (uint32_t dt = 0u; dt < MLA_FA_MAX_DT; dt++) {
				if (dt < n_dt)
					o[dt] = wmma_step(p_frag,
							  wmma_load_b_16x16<f16x8>(sh_KV, FA_P_LD, dt * 16u, 0u, lane),
							  o[dt]);
			}
		}

		/* The next iteration restages K over V_t: wait until every wave finished reading it. */
		__syncthreads();
	}

	/* Epilogue: the final chunk normalizes by the softmax denominator, an earlier one stores the running state. */
#pragma unroll
	for (uint32_t e = 0u; e < 8u; e++) {
		const uint32_t t = q0 + wave_row0 + wmma_c_row(lane, e);
		if (t >= n_items)
			continue;
		const uint32_t col = wmma_c_col(lane, e);
		const uint64_t row = static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + h;
		if (is_last == 0u && col == 0u) {
			ml[row * 2ull]        = m_reg[e];
			ml[row * 2ull + 1ull] = l_reg[e];
		}
		const float mul = (is_last != 0u) ? ((l_reg[e] > 0.0f) ? (1.0f / l_reg[e]) : 0.0f) : 1.0f;
#pragma unroll
		for (uint32_t dt = 0u; dt < MLA_FA_MAX_DT; dt++) {
			const uint32_t d = dt * 16u + col;
			if (dt < n_dt && d < v_dim)
				out[row * static_cast<uint64_t>(v_dim) + d] = o[dt][e] * mul;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* moe_router_noaux_tc                                                         */
/* -------------------------------------------------------------------------- */

/*
 * DeepSeek-family MoE routing for one token per workgroup, identical to mla_route_noaux_tc_cpu()
 * (sigmoid_gate != 0) and mla_route_softmax_cpu() (sigmoid_gate == 0):
 *   scores     s = sigmoid(logit)  (noaux_tc)  |  p = softmax(logits)  (V2)
 *   selection  s + bias[e] (bias optional, has_bias != 0)  |  p
 *   groups     with n_group > 1 only the topk_group groups with the best group score stay candidates;
 *              the group score is the sum of its two best selection scores (noaux_tc) or its best (V2);
 *              ties keep the lower group index
 *   top-k      the top_k best selection scores win (ties: lower expert index), in descending order
 *   weights    the UNBIASED s / p of the winners, divided by their sum + 1e-20 when norm_topk, times scale
 * A slot that cannot be filled gets id -1 / weight 0 (every MoE kernel skips ids outside its slice).
 * n_group is ignored (treated as 1) when it does not divide n_experts.
 */
extern "C" __global__ __launch_bounds__(128) void moe_router_noaux_tc(const float *logits,
								      const float *bias,
								      int32_t     *expert_ids,
								      float       *expert_weights,
								      uint32_t     n_tokens,
								      uint32_t     n_experts,
								      uint32_t     top_k,
								      uint32_t     n_group,
								      uint32_t     topk_group,
								      uint32_t     norm_topk,
								      uint32_t     sigmoid_gate,
								      uint32_t     has_bias,
								      float        scale)
{
	const uint32_t t = blockIdx.x;
	if (t >= n_tokens || n_experts == 0u || n_experts > MLA_ROUTER_MAX_EXPERTS || top_k == 0u ||
	    top_k > MLA_ROUTER_MAX_TOPK)
		return; /* block-uniform */

	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	__shared__ float   sh_w[MLA_ROUTER_MAX_EXPERTS];   /* weight source: s (noaux_tc) or p (softmax) */
	__shared__ float   sh_sel[MLA_ROUTER_MAX_EXPERTS]; /* selection score; -inf = not a candidate */
	__shared__ float   sh_gs[MLA_ROUTER_MAX_GROUPS];
	__shared__ float   sh_keep[MLA_ROUTER_MAX_GROUPS];
	__shared__ float   sh_red[32];
	__shared__ int32_t sh_pick_id[MLA_ROUTER_MAX_TOPK];
	__shared__ float   sh_pick_w[MLA_ROUTER_MAX_TOPK];

	const float *row = logits + static_cast<uint64_t>(t) * static_cast<uint64_t>(n_experts);

	uint32_t ng = n_group;
	if (ng == 0u || ng > MLA_ROUTER_MAX_GROUPS || (n_experts % ng) != 0u)
		ng = 1u;
	uint32_t tk_group = (topk_group < 1u) ? 1u : topk_group;
	if (tk_group > ng)
		tk_group = ng;

	if (sigmoid_gate != 0u) {
		for (uint32_t e = tid; e < n_experts; e += tg_size) {
			const float s = sigmoid_f32(row[e]);
			sh_w[e]       = s;
			sh_sel[e]     = s + ((has_bias != 0u) ? bias[e] : 0.0f);
		}
	} else {
		float lmax = -INFINITY;
		for (uint32_t e = tid; e < n_experts; e += tg_size)
			lmax = fmaxf(lmax, row[e]);
		lmax = wave32_max(lmax);
		if (lane == 0u)
			sh_red[warp] = lmax;
		__syncthreads();
		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : -INFINITY;
			v = wave32_max(v);
			if (lane == 0u)
				sh_red[0] = v;
		}
		__syncthreads();
		const float max_v = sh_red[0];
		__syncthreads(); /* every thread has read the max before sh_red is reused */

		float lsum = 0.0f;
		for (uint32_t e = tid; e < n_experts; e += tg_size) {
			const float ev = expf(row[e] - max_v);
			sh_w[e]        = ev;
			lsum += ev;
		}
		lsum = wave32_sum(lsum);
		if (lane == 0u)
			sh_red[warp] = lsum;
		__syncthreads();
		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_red[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
		}
		__syncthreads();
		const float inv_z = sh_red[0];
		for (uint32_t e = tid; e < n_experts; e += tg_size) {
			const float p = sh_w[e] * inv_z;
			sh_w[e]       = p;
			sh_sel[e]     = p;
		}
	}
	__syncthreads();

	if (ng > 1u) {
		const uint32_t gs = n_experts / ng;
		for (uint32_t g = tid; g < ng; g += tg_size) {
			float best   = -INFINITY;
			float second = -INFINITY;
			for (uint32_t j = 0u; j < gs; j++) {
				const float v = sh_sel[g * gs + j];
				if (v > best) {
					second = best;
					best   = v;
				} else if (v > second) {
					second = v;
				}
			}
			sh_gs[g]   = (sigmoid_gate != 0u && gs > 1u) ? (best + second) : best;
			sh_keep[g] = 0.0f;
		}
		__syncthreads();
		if (tid == 0u) {
			for (uint32_t k = 0u; k < tk_group; k++) {
				float bs  = -INFINITY;
				int   bgi = -1;
				for (uint32_t g = 0u; g < ng; g++) {
					if (sh_keep[g] == 0.0f && (bgi < 0 || sh_gs[g] > bs)) {
						bs  = sh_gs[g];
						bgi = static_cast<int>(g);
					}
				}
				if (bgi >= 0)
					sh_keep[bgi] = 1.0f;
			}
		}
		__syncthreads();
		for (uint32_t e = tid; e < n_experts; e += tg_size) {
			if (sh_keep[e / gs] == 0.0f)
				sh_sel[e] = -INFINITY;
		}
		__syncthreads();
	}

	for (uint32_t k = 0u; k < top_k; k++) {
		if (warp == 0u) {
			float    best_v = -INFINITY;
			uint32_t best_e = 0xFFFFFFFFu;
			for (uint32_t e = lane; e < n_experts; e += 32u) {
				const float v = sh_sel[e];
				if (v > best_v) {
					best_v = v;
					best_e = e;
				}
			}
			wave32_argmax_lowidx(best_v, best_e);
			if (lane == 0u) {
				if (best_v > -INFINITY) {
					sh_pick_id[k] = static_cast<int32_t>(best_e);
					sh_pick_w[k]  = sh_w[best_e];
					sh_sel[best_e] = -INFINITY;
				} else {
					sh_pick_id[k] = -1;
					sh_pick_w[k]  = 0.0f;
				}
			}
		}
		__syncthreads();
	}

	if (tid == 0u) {
		float sum = 0.0f;
		for (uint32_t k = 0u; k < top_k; k++) {
			if (sh_pick_id[k] >= 0)
				sum += sh_pick_w[k];
		}
		const float    inv  = (norm_topk != 0u) ? (1.0f / (sum + 1e-20f)) : 1.0f;
		const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k);
		for (uint32_t k = 0u; k < top_k; k++) {
			const int32_t id         = sh_pick_id[k];
			expert_ids[base + k]     = id;
			expert_weights[base + k] = (id >= 0) ? (sh_pick_w[k] * inv * scale) : 0.0f;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* mla_swiglu_limit                                                            */
/* -------------------------------------------------------------------------- */

/* out = silu(min(gate, limit)) * clamp(up, -limit, limit), exactly mla_swiglu() (limit > 0). */
extern "C" __global__ __launch_bounds__(256) void mla_swiglu_limit(const float *gate,
								   const float *up,
								   float       *out,
								   uint32_t     count,
								   float        limit)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	const float g = fminf(gate[gid], limit);
	const float u = fminf(fmaxf(up[gid], -limit), limit);
	out[gid]      = silu_f32(g) * u;
}

#endif /* CINDER_MLA_OPS_HIP */
