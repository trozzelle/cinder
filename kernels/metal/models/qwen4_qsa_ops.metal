/*
 * Cinder: kernels/metal/models/qwen4_qsa_ops.metal
 *
 * Qwen4Exp QSA (Sparse Indexer Attention) kernels for Metal 3.1.
 */
#ifndef CINDER_ENGINE_METAL_QWEN4_QSA_OPS_METAL
#define CINDER_ENGINE_METAL_QWEN4_QSA_OPS_METAL

/* 12. Qwen4Exp QSA (Sparse Indexer Attention) Kernels                        */
/* -------------------------------------------------------------------------- */

kernel void qsa_write_raw_k(device const float       *k_idx     [[buffer(0)]],
			    device float             *idx_k_raw [[buffer(1)]],
			    constant QsaWriteRawParams &p       [[buffer(2)]],
			    uint gid                            [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.idx_dim;
	if (gid >= total)
		return;
	const uint t = gid / p.idx_dim;
	const uint d = gid % p.idx_dim;
	idx_k_raw[ulong(p.pos + t) * ulong(p.idx_dim) + ulong(d)] = k_idx[gid];
}

/*
 * qsa_pool_keys:
 *   Grid: (n_blocks, 1, 1) TGs, 128 threads
 *   Dynamic threadgroup(0): idx_dim * sizeof(float)
 *   For each block b = b_start + bi:
 *     mean_k = mean_{m=0..kpool-1} idx_k_raw[b*kpool + m]
 *     optional RMSNorm(mean_k, index_k_norm)
 *     NeoX RoPE at position (b * kpool)
 *     write to idx_k_pool[b]
 */
kernel void qsa_pool_keys(device const float    *idx_k_raw  [[buffer(0)]],
			  device const float    *k_norm_w   [[buffer(1)]],
			  device float          *idx_k_pool [[buffer(2)]],
			  constant QsaPoolParams &p         [[buffer(3)]],
			  threadgroup float     *k_sh       [[threadgroup(0)]],
			  uint bi                           [[threadgroup_position_in_grid]],
			  uint tid                          [[thread_index_in_threadgroup]],
			  uint tg_size                      [[threads_per_threadgroup]],
			  uint sg                           [[simdgroup_index_in_threadgroup]],
			  uint lane                         [[thread_index_in_simdgroup]],
			  uint n_sg                         [[simdgroups_per_threadgroup]])
{
	if (bi >= p.n_blocks)
		return;

	const uint b = p.b_start + bi;
	const ulong raw_base = ulong(b) * ulong(p.kpool) * ulong(p.idx_dim);
	const float inv_kp   = 1.0f / float(p.kpool);

	float ss = 0.0f;
	for (uint d = tid; d < p.idx_dim; d += tg_size) {
		float acc = 0.0f;
		for (uint m = 0u; m < p.kpool; m++)
			acc += idx_k_raw[raw_base + ulong(m) * ulong(p.idx_dim) + ulong(d)];
		const float mv = acc * inv_kp;
		k_sh[d] = mv;
		ss = fma(mv, mv, ss);
	}

	if (p.has_norm != 0u) {
		ss = simd_sum(ss);
		threadgroup float tg_red[32];
		if (lane == 0u)
			tg_red[sg] = ss;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (sg == 0u) {
			float v = (lane < n_sg) ? tg_red[lane] : 0.0f;
			v = simd_sum(v);
			if (lane == 0u)
				tg_red[0] = rsqrt(v / float(p.idx_dim) + p.eps);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const float inv = tg_red[0];
		for (uint d = tid; d < p.idx_dim; d += tg_size)
			k_sh[d] = k_sh[d] * inv * k_norm_w[d];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* NeoX RoPE at position b * kpool */
	const uint half_r = p.idx_rdim >> 1;
	const float pos_f = float(b * p.kpool);
	for (uint i = tid; i < half_r; i += tg_size) {
		const float freq = 1.0f / pow(p.rope_theta, 2.0f * float(i) / float(p.idx_rdim));
		const float ang  = pos_f * freq;
		const float c    = cos(ang);
		const float s    = sin(ang);
		const float x0   = k_sh[i];
		const float x1   = k_sh[i + half_r];
		k_sh[i]          = x0 * c - x1 * s;
		k_sh[i + half_r] = x0 * s + x1 * c;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	device float *dst = idx_k_pool + ulong(b) * ulong(p.idx_dim);
	for (uint d = tid; d < p.idx_dim; d += tg_size)
		dst[d] = k_sh[d];
}

/*
 * qsa_select_blocks:
 *   Grid: (n_tokens, 1, 1) TGs, 256 threads
 *   Scores all completed blocks b < (pos + t + 1) / kpool:
 *     score[b] = scale * sum_h max(0, dot(q_idx[t, h], idx_k_pool[b]))
 *   Selects top (indexer_top_k / kpool) block indices into sel_blocks[t, :].
 *   When seq_len <= indexer_top_k, writes sel_counts[t] = 0xFFFFFFFFu (dense sentinel).
 */
kernel void qsa_select_blocks(device const float      *q_idx      [[buffer(0)]],
			      device const float      *idx_k_pool [[buffer(1)]],
			      device float            *scores_buf [[buffer(2)]],
			      device uint             *sel_blocks [[buffer(3)]],
			      device uint             *sel_counts [[buffer(4)]],
			      constant QsaSelectParams &p         [[buffer(5)]],
			      uint t                              [[threadgroup_position_in_grid]],
			      uint tid                            [[thread_index_in_threadgroup]],
			      uint tg_size                        [[threads_per_threadgroup]],
			      uint sg                             [[simdgroup_index_in_threadgroup]],
			      uint lane                           [[thread_index_in_simdgroup]],
			      uint n_sg                           [[simdgroups_per_threadgroup]])
{
	if (t >= p.n_tokens)
		return;

	const uint seq_len = p.pos + t + 1u;
	if (seq_len <= p.top_k_tok) {
		if (tid == 0u)
			sel_counts[t] = 0xFFFFFFFFu;
		return;
	}

	const uint n_full_blocks = seq_len / p.kpool;
	const uint k_sel = min(p.n_select_blocks, n_full_blocks);
	device uint *dst = sel_blocks + ulong(t) * ulong(p.n_select_blocks);
	if (k_sel == 0u) {
		if (tid == 0u)
			sel_counts[t] = 0u;
		return;
	}
	if (k_sel == n_full_blocks) {
		for (uint b = tid; b < n_full_blocks; b += tg_size)
			dst[b] = b;
		if (tid == 0u)
			sel_counts[t] = k_sel;
		return;
	}

	device float *sc_row = scores_buf + ulong(t) * ulong(p.max_blocks);
	device const float *qt = q_idx + ulong(t) * ulong(p.idx_n_heads) * ulong(p.idx_dim);

	/* 1. Compute block scores in parallel over completed blocks */
	for (uint b = tid; b < n_full_blocks; b += tg_size) {
		device const float *kb = idx_k_pool + ulong(b) * ulong(p.idx_dim);
		float s_sum = 0.0f;
		for (uint h = 0u; h < p.idx_n_heads; h++) {
			device const float *qh = qt + ulong(h) * ulong(p.idx_dim);
			float d_acc = 0.0f;
			for (uint d = 0u; d < p.idx_dim; d++)
				d_acc = fma(qh[d], kb[d], d_acc);
			if (d_acc > 0.0f)
				s_sum += d_acc;
		}
		const float sc = s_sum * p.scale;
		sc_row[b] = isnan(sc) ? -INFINITY : ((sc == 0.0f) ? 0.0f : sc);
	}
	threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

	/* 2. 4-pass 256-bin radix select of the k_sel-th largest score (deterministic tie-break by smaller block id) */
	threadgroup atomic_uint hist[CINDER_SELECT_RADIX_BINS];
	threadgroup uint pick[2];
	threadgroup uint tot[32];
	uint prefix = 0u;
	uint mask   = 0u;
	uint k_rem  = k_sel;
	for (uint pass = 0u; pass < 4u; pass++) {
		const uint shift = 24u - 8u * pass;
		for (uint i = tid; i < CINDER_SELECT_RADIX_BINS; i += tg_size)
			atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (uint b = tid; b < n_full_blocks; b += tg_size) {
			const uint key = cinder_ordered_float_key(sc_row[b]);
			if ((key & mask) == prefix)
				atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (tid == 0u) {
			uint cum = 0u;
			uint dig = 0u;
			for (int dg = int(CINDER_SELECT_RADIX_BINS) - 1; dg >= 0; dg--) {
				const uint c = atomic_load_explicit(&hist[dg], memory_order_relaxed);
				if (cum + c >= k_rem) {
					dig = uint(dg);
					break;
				}
				cum += c;
			}
			pick[0] = dig;
			pick[1] = k_rem - cum;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		prefix |= pick[0] << shift;
		mask   |= 0xFFu << shift;
		k_rem   = pick[1];
	}

	/* 3. Ascending-order compaction: all blocks strictly above threshold + first k_rem equal blocks */
	uint eq_before  = 0u;
	uint sel_before = 0u;
	for (uint base = 0u; base < n_full_blocks; base += tg_size) {
		const uint b     = base + tid;
		const bool valid = b < n_full_blocks;
		const uint key   = valid ? cinder_ordered_float_key(sc_row[b]) : 0u;
		const bool is_gt = valid && key > prefix;
		const bool is_eq = valid && key == prefix;
		uint eq_total = 0u;
		const uint eq_ex = cinder_tg_excl_scan(is_eq ? 1u : 0u, tot, sg, lane, n_sg, eq_total);
		const bool take  = is_gt || (is_eq && (eq_before + eq_ex) < k_rem);
		uint sel_total = 0u;
		const uint sel_ex = cinder_tg_excl_scan(take ? 1u : 0u, tot, sg, lane, n_sg, sel_total);
		if (take)
			dst[sel_before + sel_ex] = b;
		eq_before  += eq_total;
		sel_before += sel_total;
	}
	if (tid == 0u)
		sel_counts[t] = k_sel;
}

/* Map logical attended index u into its physical KV sequence position s. */
inline uint qsa_sparse_token_pos(uint               u,
				 bool               is_dense,
				 uint               sel_toks,
				 uint               tail_start,
				 device const uint *my_blocks,
				 uint               kpool,
				 bool               kpool_pow2,
				 uint               kpool_shift,
				 uint               kpool_mask)
{
	if (is_dense)
		return u;
	if (u < sel_toks) {
		const uint b = kpool_pow2 ? (u >> kpool_shift) : (u / kpool);
		const uint r = kpool_pow2 ? (u & kpool_mask) : (u % kpool);
		return (kpool_pow2 ? (my_blocks[b] << kpool_shift) : (my_blocks[b] * kpool)) + r;
	}
	return tail_start + (u - sel_toks);
}

/*
 * Shared sparse-GQA online-softmax accumulator over attended positions [u0, u1).
 * Keeps Q and O in registers for head_dim <= 256 (zero TG-mem traffic per token)
 * and avoids integer division when kpool is a power of two.
 */
inline void gqa_sparse_range_accum(device const float *qh,
				   device const uchar *k_pool,
				   device const uchar *v_pool,
				   device const uint  *my_blocks,
				   device const uint  *bt,
				   threadgroup float  *tg_o,
				   threadgroup float  *tg_m,
				   threadgroup float  *tg_l,
				   bool                is_dense,
				   uint                kpool,
				   uint                sel_toks,
				   uint                tail_start,
				   uint                u0,
				   uint                u1,
				   uint                kvh,
				   uint                n_kv_heads,
				   uint                hd,
				   uint                kv_type_k,
				   uint                kv_type_v,
				   uint                k_row_bytes,
				   uint                v_row_bytes,
				   float               scale,
				   uint                sg,
				   uint                lane,
				   uint                n_sg)
{
	const bool kpool_pow2  = (kpool > 0u) && ((kpool & (kpool - 1u)) == 0u);
	const uint kpool_shift = kpool_pow2 ? ctz(kpool) : 0u;
	const uint kpool_mask  = kpool - 1u;

	threadgroup float *my_o = tg_o + sg * hd;
	float m_sg = 0.0f;
	float l_sg = 0.0f;

	const bool rot_k = kv_type_is_rotated(kv_type_k);
	if (hd <= 256u) {
		const uint n_vec = (hd + 31u) >> 5;
		const bool aligned32 = ((hd & 31u) == 0u);
		float q_reg[8];
		float o_reg[8];
		for (uint j = 0u; j < n_vec; j++) {
			const uint idx = lane + (j << 5);
			float qv = (aligned32 || idx < hd) ? qh[idx] : 0.0f;
			if (rot_k)
				qv = kv_rht32_forward_wave(qv, lane);
			q_reg[j] = qv;
			o_reg[j] = 0.0f;
		}
		const bool f16_k = (kv_type_k == KV_TYPE_F16);
		const bool f16_v = (kv_type_v == KV_TYPE_F16);

		for (uint u = u0 + sg; u < u1; u += n_sg) {
			const uint s = qsa_sparse_token_pos(u, is_dense, sel_toks, tail_start, my_blocks,
							    kpool, kpool_pow2, kpool_shift, kpool_mask);
			const uint phys       = bt[s >> 4];
			const uint off_in_blk = s & 15u;
			device const uchar *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
			device const uchar *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);

			float d_acc = 0.0f;
			if (f16_k) {
				device const half *kh = (device const half *)ks;
				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						d_acc = fma(q_reg[j], float(kh[idx]), d_acc);
				}
			} else {
				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						d_acc = fma(q_reg[j], kv_load_elem(kv_type_k, ks, idx), d_acc);
				}
			}
			const float sc = simd_sum(d_acc) * scale;

			const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
			const float w     = exp(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			if (f16_v) {
				device const half *vh = (device const half *)vs;
				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						o_reg[j] = fma(w, float(vh[idx]), o_reg[j] * alpha);
				}
			} else {
				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						o_reg[j] = fma(w, kv_load_elem(kv_type_v, vs, idx), o_reg[j] * alpha);
				}
			}
		}

		for (uint j = 0u; j < n_vec; j++) {
			const uint idx = lane + (j << 5);
			if (aligned32 || idx < hd)
				my_o[idx] = o_reg[j];
		}
	} else {
		for (uint i = lane; i < hd; i += 32u)
			my_o[i] = 0.0f;

		for (uint u = u0 + sg; u < u1; u += n_sg) {
			const uint s = qsa_sparse_token_pos(u, is_dense, sel_toks, tail_start, my_blocks,
							    kpool, kpool_pow2, kpool_shift, kpool_mask);
			const uint phys       = bt[s >> 4];
			const uint off_in_blk = s & 15u;
			device const uchar *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, k_row_bytes);
			device const uchar *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, n_kv_heads, v_row_bytes);

			float d_acc = 0.0f;
			for (uint i = lane; i < hd; i += 32u) {
				float qv = qh[i];
				if (rot_k)
					qv = kv_rht32_forward_wave(qv, lane);
				d_acc = fma(qv, kv_load_elem(kv_type_k, ks, i), d_acc);
			}
			const float sc = simd_sum(d_acc) * scale;

			const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
			const float w     = exp(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			for (uint i = lane; i < hd; i += 32u)
				my_o[i] = fma(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
		}
	}

	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

/*
 * gqa_attention_sparse:
 *   Grid: (n_heads, n_tokens, 1) TGs, 128 threads (4 simdgroups)
 *   Dynamic threadgroup(0): 4 * head_dim * sizeof(float)
 */
kernel void gqa_attention_sparse(device const float          *q            [[buffer(0)]],
				 device const uchar          *k_pool       [[buffer(1)]],
				 device const uchar          *v_pool       [[buffer(2)]],
				 device const float          *gate         [[buffer(3)]],
				 device const uint           *sel_blocks   [[buffer(4)]],
				 device const uint           *sel_counts   [[buffer(5)]],
				 device const uint           *block_tables [[buffer(6)]],
				 device float                *out          [[buffer(7)]],
				 constant QsaSparseAttnParams &p           [[buffer(8)]],
				 threadgroup float           *tg_o         [[threadgroup(0)]],
				 uint2 tgid                                [[threadgroup_position_in_grid]],
				 uint  tid                                 [[thread_index_in_threadgroup]],
				 uint2 tg_size2                            [[threads_per_threadgroup]],
				 uint  sg                                  [[simdgroup_index_in_threadgroup]],
				 uint  lane                                [[thread_index_in_simdgroup]],
				 uint  n_sg                                [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_tokens)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint hd        = p.head_dim;
	const uint seq_len   = p.pos + t + 1u;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh = q + q_base;
	device const uint  *bt = block_tables + ulong(p.slot_id) * ulong(p.max_blocks_per_slot);

	const uint k_sel         = sel_counts[t];
	const bool is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint n_full_blocks = seq_len / p.kpool;
	const uint tail_start    = n_full_blocks * p.kpool;
	const uint tail_len      = seq_len - tail_start;
	const uint sel_toks      = is_dense ? seq_len : (k_sel * p.kpool);
	const uint total_attend  = is_dense ? seq_len : (sel_toks + tail_len);
	device const uint *my_blocks = sel_blocks + ulong(t) * ulong(p.max_select_blocks);

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_sparse_range_accum(qh, k_pool, v_pool, my_blocks, bt, tg_o, tg_m, tg_l,
			       is_dense, p.kpool, sel_toks, tail_start, 0u, total_attend,
			       kvh, p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
			       p.k_row_bytes, p.v_row_bytes, p.scale, sg, lane, n_sg);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	if (kv_type_is_rotated(p.kv_type_v)) {
		const uint n_grp = hd >> 5;
		for (uint g = sg; g < n_grp; g += n_sg) {
			const uint i = (g << 5) + lane;
			float acc = 0.0f;
			for (uint k = 0u; k < n_sg; k++)
				acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
			float val = kv_rht32_inverse_wave(acc * inv_l, lane);
			if (p.has_output_gate != 0u)
				val *= sigmoid_f32(gate[q_base + i]);
			out[q_base + i] = val;
		}
	} else {
		for (uint i = tid; i < hd; i += tg_size) {
			float acc = 0.0f;
			for (uint k = 0u; k < n_sg; k++)
				acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
			float val = acc * inv_l;
			if (p.has_output_gate != 0u)
				val *= sigmoid_f32(gate[q_base + i]);
			out[q_base + i] = val;
		}
	}
}

/*
 * gqa_attention_sparse_splitk:
 *   Pass 1 of Split-K sparse GQA decode; pairs with gqa_splitk_reduce.
 *   Grid: (n_heads, n_tokens, n_splits) TGs, 128 threads (4 simdgroups)
 *   Dynamic threadgroup(0): 4 * head_dim * sizeof(float)
 */
kernel void gqa_attention_sparse_splitk(device const float          *q            [[buffer(0)]],
					device const uchar          *k_pool       [[buffer(1)]],
					device const uchar          *v_pool       [[buffer(2)]],
					device const uint           *sel_blocks   [[buffer(3)]],
					device const uint           *sel_counts   [[buffer(4)]],
					device const uint           *block_tables [[buffer(5)]],
					device float                *o_out        [[buffer(6)]],
					device float2               *ml_out       [[buffer(7)]],
					constant QsaSparseAttnParams &p           [[buffer(8)]],
					threadgroup float           *tg_o         [[threadgroup(0)]],
					uint3 tgid                                [[threadgroup_position_in_grid]],
					uint  tid                                 [[thread_index_in_threadgroup]],
					uint3 tg_size3                            [[threads_per_threadgroup]],
					uint  sg                                  [[simdgroup_index_in_threadgroup]],
					uint  lane                                [[thread_index_in_simdgroup]],
					uint  n_sg                                [[simdgroups_per_threadgroup]])
{
	const uint h     = tgid.x;
	const uint t     = tgid.y;
	const uint split = tgid.z;
	if (h >= p.n_heads || t >= p.n_tokens || p.n_splits == 0u || p.n_splits > 32u || split >= p.n_splits)
		return;

	const uint seq_len       = p.pos + t + 1u;
	const uint k_sel         = sel_counts[t];
	const bool is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint n_full_blocks = seq_len / p.kpool;
	const uint tail_start    = n_full_blocks * p.kpool;
	const uint tail_len      = seq_len - tail_start;
	const uint sel_toks      = is_dense ? seq_len : (k_sel * p.kpool);
	const uint total_attend  = is_dense ? seq_len : (sel_toks + tail_len);

	const uint toks_per_split = (total_attend + p.n_splits - 1u) / p.n_splits;
	const uint u0             = split * toks_per_split;
	const ulong split_idx     = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.n_splits) + ulong(split);

	if (u0 >= total_attend) {
		if (tid == 0u)
			ml_out[split_idx] = float2(-INFINITY, 0.0f);
		return;
	}

	const uint u1        = min(total_attend, u0 + toks_per_split);
	const uint tg_size   = tg_size3.x * tg_size3.y * tg_size3.z;
	const uint hd        = p.head_dim;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh        = q + q_base;
	device const uint  *bt        = block_tables + ulong(p.slot_id) * ulong(p.max_blocks_per_slot);
	device const uint  *my_blocks = sel_blocks + ulong(t) * ulong(p.max_select_blocks);

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_sparse_range_accum(qh, k_pool, v_pool, my_blocks, bt, tg_o, tg_m, tg_l,
			       is_dense, p.kpool, sel_toks, tail_start, u0, u1,
			       kvh, p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
			       p.k_row_bytes, p.v_row_bytes, p.scale, sg, lane, n_sg);

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			const float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}

	if (tid == 0u)
		ml_out[split_idx] = float2(have_m ? m_global : -INFINITY, l_global);

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	device float *o_dst = o_out + split_idx * ulong(hd);
	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
		o_dst[i] = acc * inv_l;
	}
}

/* -------------------------------------------------------------------------- */

#endif /* CINDER_ENGINE_METAL_QWEN4_QSA_OPS_METAL */
