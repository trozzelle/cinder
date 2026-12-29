/*
 * Cinder: engine/kernels/mla_ops.metal
 *
 * Multi-head Latent Attention (ArchKind::DeepSeekMla: DeepSeek V2 / V3 / R1, Kimi K2, GLM 4.x Flash,
 * GLM 5) kernels for Metal 3.1 / 4:
 *
 *   mla_rope_interleaved     RoPE (interleaved or NeoX pairs, YaRN magnitude) of q_pe / k_pe in place
 *   mla_kv_commit            RMSNorm(c_kv) + k_pe -> one compressed latent row per token, written
 *                            into the paged cache as F16 / Q8_0 / Q4_0 (or a contiguous FP16 cache)
 *   mla_absorb_q_proj        q_nope @ W_UK   -> q_abs  [n][H][kv_lora]
 *   mla_absorb_o_proj        o_lat   @ W_UV^T -> attention output [n][H][v_head]
 *   mla_decode_splitk_p1/p2  absorbed attention over the latent cache: scores q_abs . c_kv + q_pe . k_pe,
 *                            values c_kv, 2-pass split-K log-sum-exp merge (one KV "head")
 *   mla_decompress_kv        K_nope / V = c_kv @ W_kvb^T for the whole prefix (simdgroup_matrix GEMM, FP16)
 *   mla_prefill_flash        causal tiled FlashAttention over decompressed K / V, qk_dim != v_dim
 *   moe_router_noaux_tc      sigmoid + score-correction bias (or softmax) group-limited top-k routing
 *   swiglu_limit             silu(min(gate, limit)) * clamp(up, -limit, limit)
 *   mla_moe_gate_up_limit    routed-expert gate / up (FP16 weights) with the limited SwiGLU
 *
 * The "latent row" of one token is [c_kv | k_pe] = kv_lora + rope_dim elements. It is stored with
 * the existing paged-KV layout (kv_pool_row_offset with n_kv_heads == 1: one head, row_bytes per row,
 * KV_TYPE_* element encoding) or, for the embedded MTP block, as a contiguous FP16 cache [pos][row].
 * W_kvb is the FP16 absorbed-weight cache [n_heads * (qk_nope + v_head)][kv_lora]: per head, rows
 * [0, qk_nope) are W_UK and the next v_head rows are W_UV, so one buffer serves both the absorbed
 * projections and the prefill decompression. Every other MLA matmul runs through the format-owning
 * quant registry; nothing here knows how a checkpoint stores its weights.
 *
 * Register tiles bound the geometry: kv_lora <= 512 (16 values per lane), rope_dim <= 128 (4 per
 * lane), v_head <= 256 and qk_head_dim <= 256 for the FlashAttention tiles, top_k <= 32.
 *
 * Must be #included by metal_ops.metal after metal_flash_attn.metal: it reuses KV_BLOCK_SIZE,
 * kv_pool_row_offset, kv_pack_group32, kv_load_elem, the FA_* tile constants and the metal_mma_*
 * GEMM helpers, and redefines none of them (ADR 0002 Invariant 6). Everything new is prefixed
 * mla_ / Mla / MLA_.
 */
#ifndef CINDER_ENGINE_MLA_OPS_METAL
#define CINDER_ENGINE_MLA_OPS_METAL

constant uint MLA_THREADS        = 128u; /* every kernel below runs 128 threads = 4 simdgroups */
constant uint MLA_NSG            = 4u;
constant uint MLA_MAX_KV_LORA    = 512u; /* 16 values per lane */
constant uint MLA_LANE_A         = 16u;  /* MLA_MAX_KV_LORA / 32 */
constant uint MLA_LANE_R         = 4u;   /* 128 rope elements / 32 lanes */
constant uint MLA_MAX_SPLITS     = 32u;  /* split-K merge width, as gqa_splitk_reduce */
constant uint MLA_FLASH_MAX_NT   = 32u;  /* 8-column output tiles of v_head <= 256 */
constant uint MLA_ROUTER_MAX_K   = 32u;

static_assert(MLA_THREADS == FA_THREADS && MLA_NSG == FA_NSG,
	      "MLA kernels share the FlashAttention 4-simdgroup geometry");
static_assert(MLA_LANE_A * 32u == MLA_MAX_KV_LORA, "register tile must cover kv_lora_rank");

/* -------------------------------------------------------------------------- */
/* Latent-row addressing                                                      */
/* -------------------------------------------------------------------------- */

inline device const uchar *mla_row_src(device const uchar *pool,
				       device const uint  *bt,
				       uint                pos,
				       uint                row_bytes,
				       uint                is_paged)
{
	if (is_paged != 0u)
		return pool + kv_pool_row_offset(bt[pos >> 4], 0u, pos & (KV_BLOCK_SIZE - 1u), 1u, row_bytes);
	return pool + ulong(pos) * ulong(row_bytes);
}

inline device uchar *mla_row_dst(device uchar      *pool,
				 device const uint *bt,
				 uint               pos,
				 uint               row_bytes,
				 uint               is_paged)
{
	if (is_paged != 0u)
		return pool + kv_pool_row_offset(bt[pos >> 4], 0u, pos & (KV_BLOCK_SIZE - 1u), 1u, row_bytes);
	return pool + ulong(pos) * ulong(row_bytes);
}

/* -------------------------------------------------------------------------- */
/* mla_rope_interleaved                                                       */
/*   Grid: 1D, n_tokens * n_rows * (rope_dim / 2) threads                     */
/* -------------------------------------------------------------------------- */

kernel void mla_rope_interleaved(device float            *vec       [[buffer(0)]],
				 constant uint           *positions [[buffer(1)]],
				 device const float      *inv_freq  [[buffer(2)]],
				 constant MlaRopeParams  &p         [[buffer(3)]],
				 uint gid                           [[thread_position_in_grid]])
{
	const uint half_r  = p.rope_dim >> 1;
	const uint per_tok = p.n_rows * half_r;
	if (half_r == 0u || gid >= p.n_tokens * per_tok)
		return;

	const uint t   = gid / per_tok;
	const uint rem = gid - t * per_tok;
	const uint row = rem / half_r;
	const uint i   = rem - row * half_r;
	const uint pos = (p.is_batched != 0u) ? positions[t] : (p.pos_base + t);

	const float ang = float(pos) * inv_freq[i];
	const float c   = precise::cos(ang) * p.mscale;
	const float s   = precise::sin(ang) * p.mscale;

	device float *r = vec + (ulong(t) * ulong(p.n_rows) + ulong(row)) * ulong(p.row_stride) + ulong(p.col_off);
	const uint i0 = (p.neox != 0u) ? i : (2u * i);
	const uint i1 = (p.neox != 0u) ? (i + half_r) : (2u * i + 1u);
	const float x0 = r[i0];
	const float x1 = r[i1];
	r[i0] = x0 * c - x1 * s;
	r[i1] = x0 * s + x1 * c;
}

/* -------------------------------------------------------------------------- */
/* mla_kv_commit: [c_kv | k_pe] -> latent cache row                           */
/*   Grid: (n_tokens, 1, 1) TGs, 128 threads                                  */
/*   `stage` is an FP32 scratch [n_tokens][row_elems] the packer reads back.  */
/* -------------------------------------------------------------------------- */

kernel void mla_kv_commit(device const float      *kv_raw       [[buffer(0)]],
			  device const float      *norm_w       [[buffer(1)]],
			  device float            *stage        [[buffer(2)]],
			  device uchar            *pool         [[buffer(3)]],
			  device const uint       *block_tables [[buffer(4)]],
			  constant uint           *slot_ids     [[buffer(5)]],
			  constant uint           *positions    [[buffer(6)]],
			  constant MlaCommitParams &p           [[buffer(7)]],
			  uint t                                [[threadgroup_position_in_grid]],
			  uint tid                              [[thread_index_in_threadgroup]],
			  uint sg                               [[simdgroup_index_in_threadgroup]],
			  uint lane                             [[thread_index_in_simdgroup]])
{
	if (t >= p.n_tokens)
		return;

	device const float *src = kv_raw + ulong(t) * ulong(p.row_elems);
	device float       *stg = stage + ulong(t) * ulong(p.row_elems);
	const uint kvl  = p.kv_lora;
	const uint rope = p.rope_dim;

	float ss = 0.0f;
	for (uint i = tid; i < kvl; i += MLA_THREADS) {
		const float v = src[i];
		ss = fma(v, v, ss);
	}
	ss = simd_sum(ss);
	threadgroup float tg_ss[MLA_NSG];
	if (lane == 0u)
		tg_ss[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float total = (tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3]);
	const float inv   = 1.0f / precise::sqrt(total / float(kvl) + p.eps);

	for (uint i = tid; i < kvl; i += MLA_THREADS)
		stg[i] = src[i] * inv * norm_w[i];
	for (uint j = tid; j < rope; j += MLA_THREADS)
		stg[kvl + j] = src[kvl + j];
	/* the packer threads read elements other threads staged */
	threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

	const uint sid = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint pos = (p.is_batched != 0u) ? positions[t] : (p.pos_base + t);
	device const uint *bt  = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);
	device uchar      *dst = mla_row_dst(pool, bt, pos, p.row_bytes, p.is_paged);

	if (!kv_type_uses_group32(p.kv_type)) {
		if (p.kv_type == KV_TYPE_F16) {
			device half *dh = (device half *)dst;
			for (uint i = tid; i < p.row_elems; i += MLA_THREADS)
				dh[i] = half(stg[i]);
		} else if (p.kv_type == KV_TYPE_BF16) {
			device ushort *db = (device ushort *)dst;
			for (uint i = tid; i < p.row_elems; i += MLA_THREADS)
				db[i] = f32_to_bf16_bits(stg[i]);
		} else {
			for (uint i = tid; i < p.row_elems; i += MLA_THREADS)
				dst[i] = kv_f32_to_fp8_e4m3fn(stg[i]);
		}
		return;
	}
	const uint  n_groups = p.row_elems >> 5;
	const ulong gstride  = ulong(kv_group_bytes(p.kv_type));
	for (uint g = tid; g < n_groups; g += MLA_THREADS)
		kv_pack_group32(p.kv_type, stg + ulong(g) * 32ul, dst + ulong(g) * gstride);
}

/* -------------------------------------------------------------------------- */
/* mla_absorb_q_proj: q_abs[t][h][j] = sum_i q_nope[t][h][i] * W_UK[h][i][j]  */
/*   Grid: (ceil(kv_lora / 128), n_heads, n_items) TGs, 128 threads           */
/*   Dynamic threadgroup(0): qk_nope * sizeof(float)                          */
/* -------------------------------------------------------------------------- */

kernel void mla_absorb_q_proj(device const float       *q       [[buffer(0)]],
			      device const half        *w_kvb   [[buffer(1)]],
			      device float             *q_abs   [[buffer(2)]],
			      constant MlaAbsorbParams &p       [[buffer(3)]],
			      threadgroup float        *sh_q    [[threadgroup(0)]],
			      uint3 tgid                        [[threadgroup_position_in_grid]],
			      uint  tid                         [[thread_index_in_threadgroup]])
{
	const uint h = tgid.y;
	const uint t = tgid.z;
	if (h >= p.n_heads || t >= p.n_items)
		return;

	const ulong head_idx = ulong(t) * ulong(p.n_heads) + ulong(h);
	device const float *qh = q + head_idx * ulong(p.q_stride);
	for (uint i = tid; i < p.qk_nope; i += MLA_THREADS)
		sh_q[i] = qh[i];
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint j = tgid.x * MLA_THREADS + tid;
	if (j >= p.kv_lora)
		return;

	device const half *w = w_kvb + ulong(h) * ulong(p.qk_nope + p.v_head) * ulong(p.kv_lora) + ulong(j);
	float acc = 0.0f;
	for (uint i = 0u; i < p.qk_nope; i++)
		acc = fma(sh_q[i], float(w[ulong(i) * ulong(p.kv_lora)]), acc);
	q_abs[head_idx * ulong(p.kv_lora) + ulong(j)] = acc;
}

/* -------------------------------------------------------------------------- */
/* mla_absorb_o_proj: out[t][h][i] = sum_j W_UV[h][i][j] * o_lat[t][h][j]     */
/*   Grid: (ceil(v_head / 4), n_heads, n_items) TGs, 128 threads              */
/*   Dynamic threadgroup(0): kv_lora * sizeof(float); one simdgroup per row   */
/* -------------------------------------------------------------------------- */

kernel void mla_absorb_o_proj(device const float       *o_lat   [[buffer(0)]],
			      device const half        *w_kvb   [[buffer(1)]],
			      device float             *out     [[buffer(2)]],
			      constant MlaAbsorbParams &p       [[buffer(3)]],
			      threadgroup float        *sh_o    [[threadgroup(0)]],
			      uint3 tgid                        [[threadgroup_position_in_grid]],
			      uint  tid                         [[thread_index_in_threadgroup]],
			      uint  sg                          [[simdgroup_index_in_threadgroup]],
			      uint  lane                        [[thread_index_in_simdgroup]])
{
	const uint h = tgid.y;
	const uint t = tgid.z;
	if (h >= p.n_heads || t >= p.n_items)
		return;

	const ulong head_idx = ulong(t) * ulong(p.n_heads) + ulong(h);
	device const float *oh = o_lat + head_idx * ulong(p.kv_lora);
	for (uint j = tid; j < p.kv_lora; j += MLA_THREADS)
		sh_o[j] = oh[j];
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint i = tgid.x * MLA_NSG + sg;
	if (i >= p.v_head)
		return;

	device const half *w = w_kvb + (ulong(h) * ulong(p.qk_nope + p.v_head) + ulong(p.qk_nope) + ulong(i)) * ulong(p.kv_lora);
	float acc = 0.0f;
	for (uint j = lane; j < p.kv_lora; j += 32u)
		acc = fma(float(w[j]), sh_o[j], acc);
	acc = simd_sum(acc);
	if (lane == 0u)
		out[head_idx * ulong(p.v_head) + ulong(i)] = acc;
}

/* -------------------------------------------------------------------------- */
/* mla_decode_splitk_p1 / p2: absorbed attention over the latent cache        */
/*                                                                            */
/*   p1 Grid: (n_heads, n_items, n_splits) TGs, 128 threads (4 simdgroups)    */
/*      Dynamic threadgroup(0): 4 * kv_lora * sizeof(float)                   */
/*      Item t attends to positions [0, pos(t)]; split s owns a contiguous    */
/*      run of 16-position blocks. A simdgroup scores one position at a time: */
/*      lane l holds q_abs[l + 32 i] and q_pe[l + 32 i], so a row is read     */
/*      coalesced and reduced with simd_sum. The latent row doubles as the    */
/*      value (c_kv = row[0, kv_lora)). The 4 simdgroup partials merge in     */
/*      threadgroup memory and leave as a normalized partial plus (m, l).     */
/*   p2 Grid: (n_heads, n_items) TGs, 128 threads: log-sum-exp merge of the   */
/*      splits into o_lat [n_items][n_heads][kv_lora].                        */
/* -------------------------------------------------------------------------- */

template <uint KT>
inline void mla_decode_blocks(device const uchar           *pool,
			      device const uint            *bt,
			      constant MlaDecodeParams     &p,
			      uint                          seq_len,
			      uint                          b0,
			      uint                          b1,
			      thread const float          (&qa)[MLA_LANE_A],
			      thread const float          (&qp)[MLA_LANE_R],
			      thread float                (&o)[MLA_LANE_A],
			      thread float                 &m_sg,
			      thread float                 &l_sg,
			      uint                          sg,
			      uint                          lane)
{
	const uint kvl  = p.kv_lora;
	const uint rope = p.rope_dim;
	for (uint b = b0; b < b1; b++) {
		device const uchar *blk = mla_row_src(pool, bt, b << 4, p.row_bytes, p.is_paged);
		const uint blk_len = min(KV_BLOCK_SIZE, seq_len - (b << 4));
		for (uint off = sg; off < blk_len; off += MLA_NSG) {
			device const uchar *row = blk + ulong(off) * ulong(p.row_bytes);

			float rv[MLA_LANE_A];
			float acc = 0.0f;
			#pragma unroll
			for (uint i = 0u; i < MLA_LANE_A; i++) {
				const uint d = lane + 32u * i;
				rv[i] = (d < kvl) ? kv_load_elem(KT, row, d) : 0.0f;
				acc   = fma(qa[i], rv[i], acc);
			}
			#pragma unroll
			for (uint i = 0u; i < MLA_LANE_R; i++) {
				const uint d = lane + 32u * i;
				if (d < rope)
					acc = fma(qp[i], kv_load_elem(KT, row, kvl + d), acc);
			}
			const float sc = simd_sum(acc) * p.scale;

			const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
			const float w     = exp(sc - m_new);
			l_sg = l_sg * alpha + w;
			m_sg = m_new;
			#pragma unroll
			for (uint i = 0u; i < MLA_LANE_A; i++)
				o[i] = fma(w, rv[i], o[i] * alpha);
		}
	}
}

kernel void mla_decode_splitk_p1(device const float       *q_abs        [[buffer(0)]],
				 device const float       *q            [[buffer(1)]],
				 device const uchar       *pool         [[buffer(2)]],
				 device const uint        *block_tables [[buffer(3)]],
				 constant uint            *slot_ids     [[buffer(4)]],
				 constant uint            *positions    [[buffer(5)]],
				 device float             *o_part       [[buffer(6)]],
				 device float2            *ml_part      [[buffer(7)]],
				 constant MlaDecodeParams &p            [[buffer(8)]],
				 threadgroup float        *tg_o         [[threadgroup(0)]],
				 uint3 tgid                             [[threadgroup_position_in_grid]],
				 uint  tid                              [[thread_index_in_threadgroup]],
				 uint  sg                               [[simdgroup_index_in_threadgroup]],
				 uint  lane                             [[thread_index_in_simdgroup]])
{
	const uint h     = tgid.x;
	const uint t     = tgid.y;
	const uint split = tgid.z;
	if (h >= p.n_heads || t >= p.n_items || split >= p.n_splits)
		return;

	const uint sid     = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint seq_len = (p.is_batched != 0u) ? (positions[t] + 1u) : (p.pos_base + t + 1u);
	const uint total_blks     = (seq_len + 15u) >> 4;
	const uint blks_per_split = (total_blks + p.n_splits - 1u) / p.n_splits;
	const uint b0             = split * blks_per_split;
	const ulong head_idx      = ulong(t) * ulong(p.n_heads) + ulong(h);
	const ulong split_idx     = head_idx * ulong(p.n_splits) + ulong(split);
	const uint kvl            = p.kv_lora;

	if (b0 >= total_blks) {
		if (tid == 0u)
			ml_part[split_idx] = float2(-INFINITY, 0.0f);
		return;
	}
	const uint b1 = min(total_blks, b0 + blks_per_split);

	device const float *qa_g = q_abs + head_idx * ulong(kvl);
	device const float *qp_g = q + head_idx * ulong(p.q_stride) + ulong(p.q_pe_off);
	float qa[MLA_LANE_A];
	float qp[MLA_LANE_R];
	float o[MLA_LANE_A];
	#pragma unroll
	for (uint i = 0u; i < MLA_LANE_A; i++) {
		const uint d = lane + 32u * i;
		qa[i] = (d < kvl) ? qa_g[d] : 0.0f;
		o[i]  = 0.0f;
	}
	#pragma unroll
	for (uint i = 0u; i < MLA_LANE_R; i++) {
		const uint d = lane + 32u * i;
		qp[i] = (d < p.rope_dim) ? qp_g[d] : 0.0f;
	}

	if (kv_type_is_rotated(p.kv_type)) {
		#pragma unroll
		for (uint i = 0u; i < MLA_LANE_A; i++) {
			if (32u * i < kvl)
				qa[i] = kv_rht32_forward_wave(qa[i], lane);
		}
		#pragma unroll
		for (uint i = 0u; i < MLA_LANE_R; i++) {
			if (32u * i < p.rope_dim)
				qp[i] = kv_rht32_forward_wave(qp[i], lane);
		}
	}

	device const uint *bt = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);
	float m_sg = 0.0f;
	float l_sg = 0.0f;
	if (p.kv_type == KV_TYPE_F16)
		mla_decode_blocks<KV_TYPE_F16>(pool, bt, p, seq_len, b0, b1, qa, qp, o, m_sg, l_sg, sg, lane);
	else if (p.kv_type == KV_TYPE_BF16)
		mla_decode_blocks<KV_TYPE_BF16>(pool, bt, p, seq_len, b0, b1, qa, qp, o, m_sg, l_sg, sg, lane);
	else if (p.kv_type == KV_TYPE_F8_E4M3)
		mla_decode_blocks<KV_TYPE_F8_E4M3>(pool, bt, p, seq_len, b0, b1, qa, qp, o, m_sg, l_sg, sg, lane);
	else if (p.kv_type == KV_TYPE_Q8_0)
		mla_decode_blocks<KV_TYPE_Q8_0>(pool, bt, p, seq_len, b0, b1, qa, qp, o, m_sg, l_sg, sg, lane);
	else if (p.kv_type == KV_TYPE_Q4_0)
		mla_decode_blocks<KV_TYPE_Q4_0>(pool, bt, p, seq_len, b0, b1, qa, qp, o, m_sg, l_sg, sg, lane);
	else if (p.kv_type == KV_TYPE_TQ4)
		mla_decode_blocks<KV_TYPE_TQ4>(pool, bt, p, seq_len, b0, b1, qa, qp, o, m_sg, l_sg, sg, lane);
	else
		mla_decode_blocks<KV_TYPE_TQ3>(pool, bt, p, seq_len, b0, b1, qa, qp, o, m_sg, l_sg, sg, lane);

	threadgroup float tg_m[MLA_NSG];
	threadgroup float tg_l[MLA_NSG];
	threadgroup float *my_o = tg_o + sg * kvl;
	#pragma unroll
	for (uint i = 0u; i < MLA_LANE_A; i++) {
		const uint d = lane + 32u * i;
		if (d < kvl)
			my_o[d] = o[i];
	}
	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint k = 0u; k < MLA_NSG; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}
	float l_global = 0.0f;
	float sg_scale[MLA_NSG];
	for (uint k = 0u; k < MLA_NSG; k++) {
		if (tg_l[k] > 0.0f) {
			const float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	if (tid == 0u)
		ml_part[split_idx] = float2(have_m ? m_global : -INFINITY, l_global);

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	device float *o_dst = o_part + split_idx * ulong(kvl);
	for (uint i = tid; i < kvl; i += MLA_THREADS) {
		float acc = 0.0f;
		for (uint k = 0u; k < MLA_NSG; k++)
			acc = fma(tg_o[k * kvl + i], sg_scale[k], acc);
		o_dst[i] = acc * inv_l;
	}
}

kernel void mla_decode_splitk_p2(device const float            *o_part  [[buffer(0)]],
				 device const float2           *ml_part [[buffer(1)]],
				 device float                  *o_lat   [[buffer(2)]],
				 constant MlaDecodeReduceParams &p      [[buffer(3)]],
				 uint2 tgid                             [[threadgroup_position_in_grid]],
				 uint  tid                              [[thread_index_in_threadgroup]],
				 uint  sg                               [[simdgroup_index_in_threadgroup]],
				 uint  lane                             [[thread_index_in_simdgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_items || p.n_splits == 0u || p.n_splits > MLA_MAX_SPLITS)
		return;

	const uint  n_splits = p.n_splits;
	const uint  kvl      = p.kv_lora;
	const ulong head_idx = ulong(t) * ulong(p.n_heads) + ulong(h);
	const ulong ml_base  = head_idx * ulong(n_splits);

	threadgroup float2 sh_ml[MLA_MAX_SPLITS];
	if (tid < n_splits)
		sh_ml[tid] = ml_part[ml_base + ulong(tid)];
	threadgroup_barrier(mem_flags::mem_threadgroup);

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint s = 0u; s < n_splits; s++) {
		if (sh_ml[s].y > 0.0f) {
			m_global = have_m ? max(m_global, sh_ml[s].x) : sh_ml[s].x;
			have_m = true;
		}
	}
	float w_s[MLA_MAX_SPLITS];
	float l_sum = 0.0f;
	for (uint s = 0u; s < n_splits; s++) {
		if (sh_ml[s].y > 0.0f) {
			const float w = sh_ml[s].y * exp(sh_ml[s].x - m_global);
			w_s[s] = w;
			l_sum += w;
		} else {
			w_s[s] = 0.0f;
		}
	}
	const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

	if (kv_type_is_rotated(p.kv_type)) {
		const uint n_grp = kvl >> 5;
		for (uint g = sg; g < n_grp; g += MLA_NSG) {
			const uint d = (g << 5) + lane;
			float acc = 0.0f;
			for (uint s = 0u; s < n_splits; s++) {
				if (w_s[s] > 0.0f)
					acc = fma(o_part[(ml_base + ulong(s)) * ulong(kvl) + ulong(d)], w_s[s], acc);
			}
			o_lat[head_idx * ulong(kvl) + ulong(d)] = kv_rht32_inverse_wave(acc * inv_l, lane);
		}
	} else {
		for (uint d = tid; d < kvl; d += MLA_THREADS) {
			float acc = 0.0f;
			for (uint s = 0u; s < n_splits; s++) {
				if (w_s[s] > 0.0f)
					acc = fma(o_part[(ml_base + ulong(s)) * ulong(kvl) + ulong(d)], w_s[s], acc);
			}
			o_lat[head_idx * ulong(kvl) + ulong(d)] = acc * inv_l;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* mla_decompress_kv: kvb[s][n] = sum_j c_kv[s][j] * W_kvb[n][j]              */
/*   The latent rows are read straight from the (paged) cache in whatever KV  */
/*   type it holds; FP16 operands, FP32 accumulation, FP16 output. Per head   */
/*   h the columns [h * (qk_nope + v_head), ...) are K_nope then V.           */
/*   Grid: (ceil(out_cols / 64), ceil(total / 32), 1) TGs, 128 threads        */
/* -------------------------------------------------------------------------- */

inline void mla_load_latent_tile(threadgroup half     *sh_A,
				 device const uchar   *pool,
				 device const uint    *bt,
				 uint                  m0,
				 uint                  k0,
				 uint                  M,
				 uint                  K,
				 uint                  kv_type,
				 uint                  row_bytes,
				 uint                  is_paged,
				 uint                  tid)
{
	const uint c = tid & 31u;
	const uint r = tid >> 5;
	const uint k = k0 + c;
	#pragma unroll
	for (uint i = 0u; i < MMA_BM / 4u; i++) {
		const uint rr = r + i * 4u;
		const uint m  = m0 + rr;
		float v = 0.0f;
		if (m < M && k < K)
			v = kv_load_elem(kv_type, mla_row_src(pool, bt, m, row_bytes, is_paged), k);
		if (kv_type_is_rotated(kv_type))
			v = kv_rht32_inverse_wave(v, c);
		else if (kv_type == KV_TYPE_BF16)
			v = clamp(v, -65504.0f, 65504.0f);
		sh_A[rr * MMA_LD + c] = half(v);
	}
}

inline void mla_load_weight_tile(threadgroup half  *sh_B,
				 device const half *W,
				 uint               n0,
				 uint               k0,
				 uint               R,
				 uint               K,
				 uint               tid)
{
	const uint c = tid & 31u;
	const uint r = tid >> 5;
	const uint k = k0 + c;
	#pragma unroll
	for (uint i = 0u; i < MMA_BN / 4u; i++) {
		const uint rr = r + i * 4u;
		const uint n  = n0 + rr;
		half v = half(0.0f);
		if (n < R && k < K)
			v = W[ulong(n) * ulong(K) + ulong(k)];
		sh_B[rr * MMA_LD + c] = v;
	}
}

kernel void mla_decompress_kv(device const uchar          *pool         [[buffer(0)]],
			      device const half           *w_kvb        [[buffer(1)]],
			      device half                 *kvb          [[buffer(2)]],
			      device const uint           *block_tables [[buffer(3)]],
			      constant MlaDecompressParams &p           [[buffer(4)]],
			      uint2 tgid                                [[threadgroup_position_in_grid]],
			      uint  tid                                 [[thread_index_in_threadgroup]],
			      uint  sg                                  [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_mem[MMA_SMEM_FLOATS];
	const uint n0 = tgid.x * MMA_BN;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.out_cols || m0 >= p.total)
		return;

	threadgroup half *sh_A = (threadgroup half *)sh_mem;
	threadgroup half *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m = sg >> 1;
	const uint sg_n = sg & 1u;
	device const uint *bt = block_tables + ulong(p.slot_id) * ulong(p.max_blocks_per_slot);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.kv_lora; k0 += MMA_BK) {
		mla_load_latent_tile(sh_A, pool, bt, m0, k0, p.total, p.kv_lora, p.kv_type, p.row_bytes, p.is_paged, tid);
		mla_load_weight_tile(sh_B, w_kvb, n0, k0, p.out_cols, p.kv_lora, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	/* sh_C aliases sh_A / sh_B: every simdgroup must be done reading them */
	threadgroup float *sh_C = sh_mem;
	metal_mma_stage_acc(sh_C, acc, sg_m, sg_n);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const uint c = tid & 63u;
	const uint r = tid >> 6;
	const uint n = n0 + c;
	if (n >= p.out_cols)
		return;
	#pragma unroll
	for (uint i = 0u; i < MMA_BM / 2u; i++) {
		const uint rr = r + i * 2u;
		const uint m  = m0 + rr;
		if (m < p.total)
			kvb[ulong(m) * ulong(p.out_cols) + ulong(n)] = half(sh_C[rr * MMA_BN + c]);
	}
}

/* -------------------------------------------------------------------------- */
/* mla_prefill_flash: causal tiled FlashAttention, qk_head_dim != v_head_dim  */
/*                                                                            */
/*   The geometry of gqa_attention_paged_flash (Br = 32 query rows, Bc = 16   */
/*   keys = one paged block, 4 simdgroups of 8 rows, FP16 matrix inputs, FP32 */
/*   accumulation and an exact FP32 online softmax) with runtime head sizes.  */
/*   Per head h the key row of position s is [K_nope(s, h) | k_pe(s)]: the    */
/*   first qk_nope columns come from the decompressed kvb[s][h * (nope + v)]  */
/*   and the rope tail from the latent row in the cache; V is the v_head      */
/*   columns after K_nope. Output [n_tokens][n_heads][v_head].                */
/*   Grid: (n_heads, ceil(n_tokens / 32), 1) TGs, 128 threads                 */
/*   Dynamic threadgroup(0), 16-byte multiple, in this order:                 */
/*     sh_Q  half  32 * (DQP + 8)        DQP = qk_dim rounded up to 8         */
/*     sh_KV half  16 * (max(DQP, DVP) + 8)   DVP = v_head rounded up to 8    */
/*     sh_S  float 32 * 16, sh_P half 32 * 16, o_fix float 4 * 64,            */
/*     sh_m / sh_l / sh_alpha float 32 each                                   */
/* -------------------------------------------------------------------------- */

kernel void mla_prefill_flash(device const float       *q            [[buffer(0)]],
			      device const half        *kvb          [[buffer(1)]],
			      device const uchar       *pool         [[buffer(2)]],
			      device const uint        *block_tables [[buffer(3)]],
			      device float             *out          [[buffer(4)]],
			      constant MlaFlashParams  &p            [[buffer(5)]],
			      threadgroup uchar        *tg           [[threadgroup(0)]],
			      uint2 tgid                             [[threadgroup_position_in_grid]],
			      uint  tid                              [[thread_index_in_threadgroup]],
			      uint  sg                               [[simdgroup_index_in_threadgroup]],
			      uint  lane                             [[thread_index_in_simdgroup]])
{
	const uint h  = tgid.x;
	const uint q0 = tgid.y * FA_BR;
	if (h >= p.n_heads || q0 >= p.n_tokens)
		return;

	const uint nope = p.qk_nope;
	const uint rope = p.rope_dim;
	const uint dq   = nope + rope;
	const uint dv   = p.v_head;
	const uint dqp  = (dq + 7u) & ~7u;
	const uint dvp  = (dv + 7u) & ~7u;
	const uint ldq  = dqp + 8u;
	const uint ldk  = max(dqp, dvp) + 8u;
	const uint nt   = dvp >> 3;
	const ulong ncols = ulong(p.n_heads) * ulong(nope + dv);

	threadgroup half   *sh_Q     = (threadgroup half *)tg;
	threadgroup half   *sh_KV    = sh_Q + FA_BR * ldq;
	threadgroup float  *sh_S     = (threadgroup float *)(sh_KV + FA_BC * ldk);
	threadgroup float4 *sh_S4    = (threadgroup float4 *)sh_S;
	threadgroup half   *sh_P     = (threadgroup half *)(sh_S + FA_BR * FA_BC);
	threadgroup half4  *sh_P4    = (threadgroup half4 *)sh_P;
	threadgroup float  *o_fix_sg = (threadgroup float *)(sh_P + FA_BR * FA_BC);
	threadgroup float  *sh_m     = o_fix_sg + FA_NSG * 64u;
	threadgroup float  *sh_l     = sh_m + FA_BR;
	threadgroup float  *sh_alpha = sh_l + FA_BR;
	threadgroup float  *o_fix    = o_fix_sg + sg * 64u; /* simdgroup-private 8x8 tile */

	/* Last query position of the tile; KV blocks 0 .. q_max >> 4 are the only visible ones. */
	const uint q_max = p.pos_base + min(q0 + FA_BR, p.n_tokens) - 1u;
	const uint n_blk = (q_max >> 4) + 1u;
	device const uint *bt = block_tables + ulong(p.slot_id) * ulong(p.max_blocks_per_slot);

	/* Q[q0 + r, h, d] -> sh_Q[r, d] (half); padding columns and rows past the last token are zero. */
	const ulong q_row_stride = ulong(p.n_heads) * ulong(dq);
	const ulong q_head_off   = ulong(h) * ulong(dq);
	for (uint r = 0u; r < FA_BR; r++) {
		const bool row_ok = (q0 + r) < p.n_tokens;
		for (uint d = tid; d < dqp; d += FA_THREADS) {
			float v = 0.0f;
			if (row_ok && d < dq)
				v = q[ulong(q0 + r) * q_row_stride + q_head_off + ulong(d)];
			sh_Q[r * ldq + d] = half(v);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (kv_type_is_rotated(p.kv_type)) {
		const uint n_rgrp = rope >> 5;
		const uint total_chunks = FA_BR * n_rgrp;
		for (uint chunk = sg; chunk < total_chunks; chunk += FA_NSG) {
			const uint r_q  = chunk / n_rgrp;
			const uint g_q  = chunk % n_rgrp;
			const uint d_pe = (g_q << 5) + lane;
			float v = 0.0f;
			if (q0 + r_q < p.n_tokens)
				v = q[ulong(q0 + r_q) * q_row_stride + q_head_off + ulong(nope + d_pe)];
			v = kv_rht32_forward_wave(v, lane);
			sh_Q[r_q * ldq + nope + d_pe] = half(v);
		}
	}
	if (tid < FA_BR) {
		sh_m[tid] = -INFINITY;
		sh_l[tid] = 0.0f;
	}

	simdgroup_float8x8 o[MLA_FLASH_MAX_NT];
	#pragma unroll
	for (uint t = 0u; t < MLA_FLASH_MAX_NT; t++)
		o[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

	/* Softmax lane mapping: lane -> row sg*8 + (lane >> 2), columns 4*(lane & 3) .. +3. */
	const uint rr = lane >> 2;
	const uint r  = sg * 8u + rr;
	const uint qd = lane & 3u;

	for (uint blk_idx = 0u; blk_idx < n_blk; blk_idx++) {
		const uint kv_start = blk_idx << 4;

		/* 1. K tile -> sh_KV. Rows no query of the tile can see (maybe unwritten) are zero. */
		for (uint j = 0u; j < FA_BC; j++) {
			const bool vis = (kv_start + j) <= q_max;
			device const half  *kv_row = kvb + ulong(kv_start + j) * ncols + ulong(h) * ulong(nope + dv);
			device const uchar *lat    = vis ? mla_row_src(pool, bt, kv_start + j, p.row_bytes, p.is_paged) : pool;
			for (uint d = tid; d < dqp; d += FA_THREADS) {
				half v = half(0.0f);
				if (vis && d < nope)
					v = kv_row[d];
				else if (vis && d < dq) {
					float kv_v = kv_load_elem(p.kv_type, lat, p.kv_lora + (d - nope));
					if (p.kv_type == KV_TYPE_BF16)
						kv_v = clamp(kv_v, -65504.0f, 65504.0f);
					v = half(kv_v);
				}
				sh_KV[j * ldk + d] = v;
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		/* 2. S[8 x 16] = Q[8 x DQP] @ K^T[DQP x 16], FP32 accumulation. */
		simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
		simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
		for (uint d0 = 0u; d0 < dqp; d0 += 8u) {
			simdgroup_half8x8 qa;
			simdgroup_half8x8 kb0;
			simdgroup_half8x8 kb1;
			simdgroup_load(qa, sh_Q + (sg * 8u) * ldq + d0, ldq);
			simdgroup_load(kb0, sh_KV + d0, ldk, ulong2(0, 0), true);
			simdgroup_load(kb1, sh_KV + 8u * ldk + d0, ldk, ulong2(0, 0), true);
			simdgroup_multiply_accumulate(s0, qa, kb0, s0);
			simdgroup_multiply_accumulate(s1, qa, kb1, s1);
		}
		simdgroup_store(s0, sh_S + (sg * 8u) * FA_BC, FA_BC);
		simdgroup_store(s1, sh_S + (sg * 8u) * FA_BC + 8u, FA_BC);
		simdgroup_barrier(mem_flags::mem_threadgroup);

		/* 3. Exact FP32 online softmax over this simdgroup's 8 rows. */
		float4 sv = sh_S4[r * 4u + qd] * p.scale;
		if (kv_start + (FA_BC - 1u) > p.pos_base + q0) {
			const uint q_pos = p.pos_base + q0 + r;
			const uint kv_c  = kv_start + 4u * qd;
			sv.x = (kv_c + 0u > q_pos) ? -INFINITY : sv.x;
			sv.y = (kv_c + 1u > q_pos) ? -INFINITY : sv.y;
			sv.z = (kv_c + 2u > q_pos) ? -INFINITY : sv.z;
			sv.w = (kv_c + 3u > q_pos) ? -INFINITY : sv.w;
		}

		float mx = max(max(sv.x, sv.y), max(sv.z, sv.w));
		mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
		mx = max(mx, simd_shuffle_xor(mx, ushort(2)));

		const float m_old = sh_m[r];
		const float l_old = sh_l[r];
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

		sh_P4[r * 4u + qd] = half4(pv);
		if (qd == 0u) {
			sh_m[r]     = m_new;
			sh_l[r]     = l_old * alpha + ps;
			sh_alpha[r] = alpha;
		}
		simdgroup_barrier(mem_flags::mem_threadgroup);

		/* 4. Rescale O by alpha, only when a row of this simdgroup raised its running max. */
		if (simd_any(grew)) {
			const float a_lo = sh_alpha[sg * 8u + (lane >> 3)];
			const float a_hi = sh_alpha[sg * 8u + (lane >> 3) + 4u];
			#pragma unroll
			for (uint t = 0u; t < MLA_FLASH_MAX_NT; t++) {
				if (t < nt) {
					simdgroup_store(o[t], o_fix, 8u);
					simdgroup_barrier(mem_flags::mem_threadgroup);
					o_fix[lane]       *= a_lo;
					o_fix[lane + 32u] *= a_hi;
					simdgroup_barrier(mem_flags::mem_threadgroup);
					simdgroup_load(o[t], o_fix, 8u);
					simdgroup_barrier(mem_flags::mem_threadgroup);
				}
			}
		}

		/* 5. V tile -> sh_KV (every simdgroup must be done reading K first). */
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (uint j = 0u; j < FA_BC; j++) {
			const bool vis = (kv_start + j) <= q_max;
			device const half *v_row = kvb + ulong(kv_start + j) * ncols + ulong(h) * ulong(nope + dv) + ulong(nope);
			for (uint d = tid; d < dvp; d += FA_THREADS) {
				half v = half(0.0f);
				if (vis && d < dv)
					v = v_row[d];
				sh_KV[j * ldk + d] = v;
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		/* O[8 x DVP] += P[8 x 16] @ V[16 x DVP]: two 8-deep steps per 8x8 output tile. */
		simdgroup_half8x8 pa0;
		simdgroup_half8x8 pa1;
		simdgroup_load(pa0, sh_P + (sg * 8u) * FA_BC, FA_BC);
		simdgroup_load(pa1, sh_P + (sg * 8u) * FA_BC + 8u, FA_BC);
		#pragma unroll
		for (uint t = 0u; t < MLA_FLASH_MAX_NT; t++) {
			if (t < nt) {
				simdgroup_half8x8 vb0;
				simdgroup_half8x8 vb1;
				simdgroup_load(vb0, sh_KV + t * 8u, ldk);
				simdgroup_load(vb1, sh_KV + 8u * ldk + t * 8u, ldk);
				simdgroup_multiply_accumulate(o[t], pa0, vb0, o[t]);
				simdgroup_multiply_accumulate(o[t], pa1, vb1, o[t]);
			}
		}
		/* Everyone is done reading V (and sh_P) before the next pass restages K. */
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	/*
	 * Epilogue: out[(q0 + row) * n_heads * v_head + h * v_head + d] = O / l. Each lane owns tile
	 * elements lane (row er) and lane + 32 (row er + 4) of every 8x8 O tile, read back through
	 * the simdgroup-private o_fix tile. sh_l is final: the loop ends in a barrier.
	 */
	const uint  er     = lane >> 3;
	const uint  r_lo   = sg * 8u + er;
	const uint  r_hi   = r_lo + 4u;
	const float l_lo   = sh_l[r_lo];
	const float l_hi   = sh_l[r_hi];
	const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
	const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
	const bool  ok_lo  = (q0 + r_lo) < p.n_tokens;
	const bool  ok_hi  = (q0 + r_hi) < p.n_tokens;
	const ulong out_row_stride = ulong(p.n_heads) * ulong(dv);
	const ulong out_col        = ulong(h) * ulong(dv) + ulong(lane & 7u);
	const ulong off_lo = ulong(q0 + r_lo) * out_row_stride + out_col;
	const ulong off_hi = ulong(q0 + r_hi) * out_row_stride + out_col;
	#pragma unroll
	for (uint t = 0u; t < MLA_FLASH_MAX_NT; t++) {
		if (t < nt) {
			simdgroup_store(o[t], o_fix, 8u);
			simdgroup_barrier(mem_flags::mem_threadgroup);
			const float v_lo = o_fix[lane] * inv_lo;
			const float v_hi = o_fix[lane + 32u] * inv_hi;
			const uint  col  = t * 8u + (lane & 7u);
			if (col < dv) {
				if (ok_lo)
					out[off_lo + ulong(t * 8u)] = v_lo;
				if (ok_hi)
					out[off_hi + ulong(t * 8u)] = v_hi;
			}
			simdgroup_barrier(mem_flags::mem_threadgroup);
		}
	}
}

/* -------------------------------------------------------------------------- */
/* moe_router_noaux_tc: group-limited top-k expert routing                    */
/*                                                                            */
/*   sigmoid != 0 (DeepSeek V3 "noaux_tc"): s = sigmoid(logit), experts are   */
/*     ranked by s + bias, a group scores the sum of its two best ranks, the  */
/*     output weights are the unbiased s.                                     */
/*   sigmoid == 0 (DeepSeek V2 group-limited greedy): s = softmax(logits),    */
/*     ranked by s, a group scores its best rank.                             */
/*   The topk_group best groups (score desc, lower group first) form the      */
/*   candidate set; the top_k best candidates (rank desc, lower expert first) */
/*   win. Weights: s[e] * (norm ? 1 / (sum + 1e-20) : 1) * routed_scale.      */
/*   Slots that cannot be filled (fewer candidates than top_k) hold id -1 /   */
/*   weight 0. n_group == 0 or n_experts % n_group != 0 means one group.      */
/*   Grid: (n_tokens, 1, 1) TGs, 128 threads                                  */
/*   Dynamic threadgroup(0): (2 * n_experts + 2 * max(n_group, 1)) floats:    */
/*     rank[E], weight_src[E], group_score[G], group_flag[G]                  */
/* -------------------------------------------------------------------------- */

kernel void moe_router_noaux_tc(device const float     *logits  [[buffer(0)]],
				device const float     *bias    [[buffer(1)]],
				device int             *out_ids [[buffer(2)]],
				device float           *out_wts [[buffer(3)]],
				constant MlaRouterParams &p     [[buffer(4)]],
				threadgroup float      *tg      [[threadgroup(0)]],
				uint t                          [[threadgroup_position_in_grid]],
				uint tid                        [[thread_index_in_threadgroup]],
				uint sg                         [[simdgroup_index_in_threadgroup]],
				uint lane                       [[thread_index_in_simdgroup]])
{
	if (t >= p.n_tokens)
		return;

	const uint E = p.n_experts;
	const uint K = min(p.top_k, MLA_ROUTER_MAX_K);
	uint G = p.n_group;
	if (G == 0u || (E % G) != 0u)
		G = 1u;
	const uint TGRP = min(max(p.topk_group, 1u), G);
	const uint gs   = E / G;
	const bool sigm = p.sigmoid != 0u;

	threadgroup float *sel    = tg;
	threadgroup float *wsrc   = tg + E;
	threadgroup float *gscore = tg + 2u * E;
	threadgroup float *gflag  = gscore + G;
	threadgroup float red[MLA_NSG];
	threadgroup float red_v[MLA_NSG];
	threadgroup uint  red_i[MLA_NSG];
	threadgroup int   pick[MLA_ROUTER_MAX_K];

	device const float *lg = logits + ulong(t) * ulong(E);
	if (sigm) {
		for (uint e = tid; e < E; e += MLA_THREADS) {
			const float s = 1.0f / (1.0f + exp(-lg[e]));
			wsrc[e] = s;
			sel[e]  = s + ((p.has_bias != 0u) ? bias[e] : 0.0f);
		}
	} else {
		float mx = -INFINITY;
		for (uint e = tid; e < E; e += MLA_THREADS)
			mx = max(mx, lg[e]);
		mx = simd_max(mx);
		if (lane == 0u)
			red[sg] = mx;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		mx = max(max(red[0], red[1]), max(red[2], red[3]));
		threadgroup_barrier(mem_flags::mem_threadgroup);

		float z = 0.0f;
		for (uint e = tid; e < E; e += MLA_THREADS) {
			const float ev = exp(lg[e] - mx);
			wsrc[e] = ev;
			z += ev;
		}
		z = simd_sum(z);
		if (lane == 0u)
			red[sg] = z;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		z = (red[0] + red[1]) + (red[2] + red[3]);
		const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
		for (uint e = tid; e < E; e += MLA_THREADS) {
			const float s = wsrc[e] * inv_z;
			wsrc[e] = s;
			sel[e]  = s;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (G > 1u) {
		for (uint g = tid; g < G; g += MLA_THREADS) {
			float best   = -INFINITY;
			float second = -INFINITY;
			for (uint j = 0u; j < gs; j++) {
				const float v = sel[g * gs + j];
				if (v > best) {
					second = best;
					best   = v;
				} else if (v > second) {
					second = v;
				}
			}
			gscore[g] = (sigm && gs > 1u) ? (best + second) : best;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (uint g = tid; g < G; g += MLA_THREADS) {
			const float mine = gscore[g];
			uint rank = 0u;
			for (uint g2 = 0u; g2 < G; g2++) {
				const float other = gscore[g2];
				rank += (other > mine || (other == mine && g2 < g)) ? 1u : 0u;
			}
			gflag[g] = (rank < TGRP) ? 1.0f : 0.0f;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	const uint n_cand = (G > 1u) ? (TGRP * gs) : E;
	const uint n_pick = min(K, n_cand);
	for (uint k = 0u; k < n_pick; k++) {
		float bv = -INFINITY;
		uint  bi = 0xFFFFFFFFu;
		for (uint e = tid; e < E; e += MLA_THREADS) {
			if (G > 1u && gflag[e / gs] == 0.0f)
				continue;
			const float v = sel[e];
			if (v > bv) {
				bv = v;
				bi = e;
			}
		}
		#pragma unroll
		for (ushort off = 16; off > 0; off >>= 1) {
			const float ov = simd_shuffle_xor(bv, off);
			const uint  oi = simd_shuffle_xor(bi, off);
			if (ov > bv || (ov == bv && oi < bi)) {
				bv = ov;
				bi = oi;
			}
		}
		if (lane == 0u) {
			red_v[sg] = bv;
			red_i[sg] = bi;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		float fv = red_v[0];
		uint  fi = red_i[0];
		for (uint s = 1u; s < MLA_NSG; s++) {
			const float ov = red_v[s];
			const uint  oi = red_i[s];
			if (ov > fv || (ov == fv && oi < fi)) {
				fv = ov;
				fi = oi;
			}
		}
		if (tid == 0u) {
			pick[k] = (fi < E) ? int(fi) : -1;
			if (fi < E)
				sel[fi] = -INFINITY;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	if (tid == 0u) {
		float sum = 0.0f;
		for (uint k = 0u; k < n_pick; k++) {
			if (pick[k] >= 0)
				sum += wsrc[pick[k]];
		}
		const float inv = (p.norm_topk != 0u) ? (1.0f / (sum + 1e-20f)) : 1.0f;
		const ulong base = ulong(t) * ulong(p.top_k);
		for (uint k = 0u; k < p.top_k; k++) {
			const bool ok = (k < n_pick) && (pick[k] >= 0);
			out_ids[base + ulong(k)] = ok ? pick[k] : -1;
			out_wts[base + ulong(k)] = ok ? (wsrc[pick[k]] * inv * p.routed_scale) : 0.0f;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* swiglu_limit / mla_moe_gate_up_limit: SwiGLU with clamped gate and up      */
/* -------------------------------------------------------------------------- */

inline float mla_swiglu_limited(float gate, float up, float limit)
{
	gate = min(gate, limit);
	up   = clamp(up, -limit, limit);
	return silu_f32(gate) * up;
}

kernel void swiglu_limit(device const float       *gate [[buffer(0)]],
			 device const float       *up   [[buffer(1)]],
			 device float             *out  [[buffer(2)]],
			 constant SwigluLimitParams &p  [[buffer(3)]],
			 uint gid                       [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	float g, u;
	if (p.fused != 0u && p.d_ff > 0u) {
		const ulong row = ulong(gid) / ulong(p.d_ff);
		const ulong col = ulong(gid) - row * ulong(p.d_ff);
		const ulong base = row * 2ul * ulong(p.d_ff);
		g = gate[base + col];
		u = gate[base + ulong(p.d_ff) + col];
	} else {
		g = gate[gid];
		u = up[gid];
	}
	out[gid] = mla_swiglu_limited(g, u, p.limit);
}

/*
 * One (token, expert slot) pair per threadgroup row: moe_act[slot][r] = swiglu_limit(gate_r . x, up_r . x)
 * for the experts this backend owns ([exp_start, exp_end)); other slots (and id -1) are left untouched.
 * gate_w / up_w are FP16 [n_local][d_ff_exp][d_model]; one simdgroup computes one output row.
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1) TGs, 128 threads
 */
kernel void mla_moe_gate_up_limit(device const float       *x          [[buffer(0)]],
				  device const half        *gate_w     [[buffer(1)]],
				  device const half        *up_w       [[buffer(2)]],
				  device const int         *expert_ids [[buffer(3)]],
				  device float             *moe_act    [[buffer(4)]],
				  constant MlaMoeLimitParams &p        [[buffer(5)]],
				  uint2 tgid                           [[threadgroup_position_in_grid]],
				  uint  sg                             [[simdgroup_index_in_threadgroup]],
				  uint  lane                           [[thread_index_in_simdgroup]])
{
	const uint slot = tgid.y;
	if (slot >= p.n_tokens * p.top_k)
		return;
	const int eid = expert_ids[slot];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;
	const uint r = tgid.x * MLA_NSG + sg;
	if (r >= p.d_ff_exp)
		return;

	device const float *xr = x + ulong(slot / p.top_k) * ulong(p.d_model);
	const ulong base = (ulong(uint(eid) - p.exp_start) * ulong(p.d_ff_exp) + ulong(r)) * ulong(p.d_model);
	device const half *gr = gate_w + base;
	device const half *ur = up_w + base;
	float g = 0.0f;
	float u = 0.0f;
	for (uint d = lane; d < p.d_model; d += 32u) {
		const float xv = xr[d];
		g = fma(float(gr[d]), xv, g);
		u = fma(float(ur[d]), xv, u);
	}
	g = simd_sum(g);
	u = simd_sum(u);
	if (lane == 0u)
		moe_act[ulong(slot) * ulong(p.d_ff_exp) + ulong(r)] = mla_swiglu_limited(g, u, p.limit);
}

#endif /* CINDER_ENGINE_MLA_OPS_METAL */
