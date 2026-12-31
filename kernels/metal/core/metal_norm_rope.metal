/*
 * Cinder: kernels/metal/core/metal_norm_rope.metal
 *
 * RMSNorm, Q/K/V split, RoPE / MRoPE, attn temp scale, hidden inject, and KV cache writes.
 */
#ifndef CINDER_ENGINE_METAL_NORM_ROPE_METAL
#define CINDER_ENGINE_METAL_NORM_ROPE_METAL

/* -------------------------------------------------------------------------- */
/* 2. rmsnorm: per-row RMSNorm (supports in-place and x_elem_offset)          */
/*    Grid: (n_rows, 1, 1) threadgroups, <= 256 threads per threadgroup       */
/* -------------------------------------------------------------------------- */

inline float rmsnorm_row_inv(device const float *xr,
			     uint                dim,
			     float               eps,
			     threadgroup float  *tg_sum,
			     uint                tid,
			     uint                tg_size,
			     uint                sg,
			     uint                lane,
			     uint                n_sg)
{
	float ss = 0.0f;
	for (uint i = tid; i < dim; i += tg_size) {
		const float v = xr[i];
		ss = fma(v, v, ss);
	}
	ss = simd_sum(ss);
	if (lane == 0u)
		tg_sum[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float val = (lane < n_sg) ? tg_sum[lane] : 0.0f;
		val = simd_sum(val);
		if (lane == 0u)
			tg_sum[0] = rsqrt(val / float(dim) + eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return tg_sum[0];
}

kernel void rmsnorm(device const float    *x   [[buffer(0)]],
		    device const float    *w   [[buffer(1)]],
		    device float          *out [[buffer(2)]],
		    constant RmsNormParams &p  [[buffer(3)]],
		    uint tgid                  [[threadgroup_position_in_grid]],
		    uint tid                   [[thread_index_in_threadgroup]],
		    uint tg_size               [[threads_per_threadgroup]],
		    uint sg                    [[simdgroup_index_in_threadgroup]],
		    uint lane                  [[thread_index_in_simdgroup]],
		    uint n_sg                  [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_rows)
		return;

	device const float *xr = x + ulong(p.x_elem_offset) + ulong(tgid) * ulong(p.dim);
	device float *yr = out + ulong(tgid) * ulong(p.dim);
	threadgroup float tg_sum[32];
	const float inv = rmsnorm_row_inv(xr, p.dim, p.eps, tg_sum, tid, tg_size, sg, lane, n_sg);
	for (uint i = tid; i < p.dim; i += tg_size)
		yr[i] = xr[i] * inv * w[i];
}

kernel void rmsnorm_unit(device const float    *x   [[buffer(0)]],
			 device float          *out [[buffer(1)]],
			 constant RmsNormParams &p  [[buffer(2)]],
			 uint tgid                  [[threadgroup_position_in_grid]],
			 uint tid                   [[thread_index_in_threadgroup]],
			 uint tg_size               [[threads_per_threadgroup]],
			 uint sg                    [[simdgroup_index_in_threadgroup]],
			 uint lane                  [[thread_index_in_simdgroup]],
			 uint n_sg                  [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_rows)
		return;

	device const float *xr = x + ulong(p.x_elem_offset) + ulong(tgid) * ulong(p.dim);
	device float *yr = out + ulong(tgid) * ulong(p.dim);
	threadgroup float tg_sum[32];
	const float inv = rmsnorm_row_inv(xr, p.dim, p.eps, tg_sum, tid, tg_size, sg, lane, n_sg);
	for (uint i = tid; i < p.dim; i += tg_size)
		yr[i] = xr[i] * inv;
}


/* -------------------------------------------------------------------------- */
/* 4. Full-attention prep: split_q_gate, rope_apply, kv_cache_write           */
/* -------------------------------------------------------------------------- */

kernel void split_q_gate(device const float       *q_raw    [[buffer(0)]],
			 device float             *q_out    [[buffer(1)]],
			 device float             *gate_out [[buffer(2)]],
			 constant SplitQGateParams &p       [[buffer(3)]],
			 uint gid                           [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.n_heads * p.head_dim;
	if (gid >= total)
		return;

	const uint hd = p.head_dim;
	const uint head_idx = gid / hd;
	const uint d = gid % hd;
	const ulong src_base = ulong(head_idx) * ulong(2u * hd);
	q_out[gid]    = q_raw[src_base + d];
	gate_out[gid] = q_raw[src_base + hd + d];
}

kernel void split_qkv_rows(device const float      *qkv [[buffer(0)]],
			   device float            *q   [[buffer(1)]],
			   device float            *k   [[buffer(2)]],
			   device float            *v   [[buffer(3)]],
			   constant SplitQkvParams &p   [[buffer(4)]],
			   uint gid                     [[thread_position_in_grid]])
{
	const uint row_dim = p.q_dim + 2u * p.kv_dim;
	const ulong total  = ulong(p.n_tokens) * ulong(row_dim);
	if (ulong(gid) >= total)
		return;

	const uint t = gid / row_dim;
	const uint c = gid - t * row_dim;
	if (c < p.q_dim) {
		q[ulong(t) * ulong(p.q_dim) + ulong(c)] = qkv[gid];
	} else if (c < p.q_dim + p.kv_dim) {
		k[ulong(t) * ulong(p.kv_dim) + ulong(c - p.q_dim)] = qkv[gid];
	} else {
		v[ulong(t) * ulong(p.kv_dim) + ulong(c - p.q_dim - p.kv_dim)] = qkv[gid];
	}
}

kernel void split_pair_rows(device const float       *ab  [[buffer(0)]],
			    device float             *a   [[buffer(1)]],
			    device float             *b   [[buffer(2)]],
			    constant SplitPairParams &p   [[buffer(3)]],
			    uint gid                      [[thread_position_in_grid]])
{
	const uint row_dim = p.a_dim + p.b_dim;
	const ulong total  = ulong(p.n_tokens) * ulong(row_dim);
	if (ulong(gid) >= total)
		return;

	const uint t = gid / row_dim;
	const uint c = gid - t * row_dim;
	if (c < p.a_dim) {
		a[ulong(t) * ulong(p.a_dim) + ulong(c)] = ab[gid];
	} else {
		b[ulong(t) * ulong(p.b_dim) + ulong(c - p.a_dim)] = ab[gid];
	}
}

inline void rope_apply_pair(device float       *vec,
			    uint                t,
			    uint                h,
			    uint                i,
			    uint                pos_t,
			    device const float *inv_freq,
			    constant RopeParams &p)
{
	const uint half_r = p.rotary_dim >> 1;
	const float ang  = float(pos_t) * inv_freq[i];
	const float c    = cos(ang) * p.mscale;
	const float s    = sin(ang) * p.mscale;

	const ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
	const uint idx0  = (p.rope_neox != 0u) ? i : (2u * i);
	const uint idx1  = (p.rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

kernel void rope_apply(device float       *vec      [[buffer(0)]],
		       device const float *inv_freq [[buffer(1)]],
		       constant RopeParams &p       [[buffer(2)]],
		       uint gid                [[thread_position_in_grid]])
{
	const uint half_r = p.rotary_dim >> 1;
	const uint total = p.n_tokens * p.n_heads * half_r;
	if (gid >= total)
		return;

	const uint i  = gid % half_r;
	const uint th = gid / half_r;
	const uint t  = th / p.n_heads;
	const uint h  = th % p.n_heads;
	rope_apply_pair(vec, t, h, i, p.pos + t, inv_freq, p);
}

kernel void rope_apply_batched(device float        *vec       [[buffer(0)]],
			       constant uint       *positions [[buffer(1)]],
			       device const float  *inv_freq  [[buffer(2)]],
			       constant RopeParams &p         [[buffer(3)]],
			       uint gid                       [[thread_position_in_grid]])
{
	const uint half_r = p.rotary_dim >> 1;
	const uint total = p.n_tokens * p.n_heads * half_r;
	if (gid >= total)
		return;

	const uint i  = gid % half_r;
	const uint th = gid / half_r;
	const uint t  = th / p.n_heads;
	const uint h  = th % p.n_heads;
	rope_apply_pair(vec, t, h, i, positions[t], inv_freq, p);
}

/*
 * rope_apply_mrope: 3D multimodal RoPE for an explicit prefill chunk. Rotary pair i of token t
 * is rotated by pos_3d[t * 3 + axis_lut[i]] (axis 0 = T, 1 = H, 2 = W), clamped to >= 0, with
 * the same inv_freq table, mscale and NeoX / interleaved pairing as rope_apply (and CpuRefBackend).
 */
kernel void rope_apply_mrope(device float          *vec      [[buffer(0)]],
			     device const float    *inv_freq [[buffer(1)]],
			     device const int      *pos_3d   [[buffer(2)]],
			     device const uchar    *axis_lut [[buffer(3)]],
			     constant RopeMropeParams &p     [[buffer(4)]],
			     uint gid                        [[thread_position_in_grid]])
{
	const uint half_r = p.rotary_dim >> 1;
	const uint total  = p.n_tokens * p.n_heads * half_r;
	if (gid >= total)
		return;

	const uint i  = gid % half_r;
	const uint th = gid / half_r;
	const uint t  = th / p.n_heads;
	const uint h  = th % p.n_heads;

	const int   pos = max(0, pos_3d[ulong(t) * 3ul + ulong(axis_lut[i])]);
	const float ang = float(pos) * inv_freq[i];
	const float c   = cos(ang) * p.mscale;
	const float s   = sin(ang) * p.mscale;

	const ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
	const uint idx0  = (p.rope_neox != 0u) ? i : (2u * i);
	const uint idx1  = (p.rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

/*
 * q_attn_temp_scale: position-dependent Q temperature scaling (Llama 4 NoPE / Mistral 3):
 *   tau(pos) = 1.0 + attn_temp_scale * log1p(floor((pos + attn_temp_pos_offset) / attn_temp_floor_scale))
 */
kernel void q_attn_temp_scale(device float             *q         [[buffer(0)]],
			      constant uint            *positions [[buffer(1)]],
			      constant QAttnTempParams &p         [[buffer(2)]],
			      uint gid                            [[thread_position_in_grid]])
{
	const uint  row_dim = p.n_heads * p.head_dim;
	const ulong total   = ulong(p.n_tokens) * ulong(row_dim);
	if (ulong(gid) >= total || p.attn_temp_scale <= 0.0f || p.attn_temp_floor_scale <= 0.0f)
		return;

	const uint  t      = gid / row_dim;
	const uint  pos    = (p.is_batched != 0u) ? positions[t] : (p.pos_base + t);
	const float bucket = floor((float(pos) + p.attn_temp_pos_offset) / p.attn_temp_floor_scale);
	const float mult   = 1.0f + p.attn_temp_scale * log(1.0f + bucket);
	q[gid] *= mult;
}

/*
 * inject_hidden_rows / add_hidden_rows: row r of emb [n_rows, d_model] overwrites (or is added
 * to) hidden row row_indices[r], broadcast across all hc_mult residual streams. Row indices must
 * be unique; out-of-chunk rows are skipped.
 */
kernel void inject_hidden_rows(device float            *hidden      [[buffer(0)]],
			       device const uint       *row_indices [[buffer(1)]],
			       device const float      *emb         [[buffer(2)]],
			       constant InjectRowsParams &p         [[buffer(3)]],
			       uint gid                             [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_rows) * ulong(p.hc_mult) * ulong(p.d_model);
	if (ulong(gid) >= total)
		return;
	const uint  d   = gid % p.d_model;
	const uint  rc  = gid / p.d_model;
	const uint  c   = rc % p.hc_mult;
	const uint  r   = rc / p.hc_mult;
	const uint  row = row_indices[r];
	if (row >= p.n_tokens)
		return;
	const ulong dst = (ulong(row) * ulong(p.hc_mult) + ulong(c)) * ulong(p.d_model) + ulong(d);
	hidden[dst] = emb[ulong(r) * ulong(p.d_model) + ulong(d)];
}

kernel void add_hidden_rows(device float            *hidden      [[buffer(0)]],
			    device const uint       *row_indices [[buffer(1)]],
			    device const float      *emb         [[buffer(2)]],
			    constant InjectRowsParams &p         [[buffer(3)]],
			    uint gid                             [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_rows) * ulong(p.hc_mult) * ulong(p.d_model);
	if (ulong(gid) >= total)
		return;
	const uint  d   = gid % p.d_model;
	const uint  rc  = gid / p.d_model;
	const uint  c   = rc % p.hc_mult;
	const uint  r   = rc / p.hc_mult;
	const uint  row = row_indices[r];
	if (row >= p.n_tokens)
		return;
	const ulong dst = (ulong(row) * ulong(p.hc_mult) + ulong(c)) * ulong(p.d_model) + ulong(d);
	hidden[dst] += emb[ulong(r) * ulong(p.d_model) + ulong(d)];
}

kernel void kv_cache_write(device const float    *k_in    [[buffer(0)]],
			   device const float    *v_in    [[buffer(1)]],
			   device half           *k_cache [[buffer(2)]],
			   device half           *v_cache [[buffer(3)]],
			   constant KvWriteParams &p      [[buffer(4)]],
			   uint gid                       [[thread_position_in_grid]])
{
	const uint stride = p.n_kv_heads * p.head_dim;
	const uint total  = p.n_tokens * stride;
	if (gid >= total)
		return;

	const uint t   = gid / stride;
	const uint rem = gid % stride;
	const ulong dst = ulong(p.pos + t) * ulong(stride) + ulong(rem);
	k_cache[dst] = half(k_in[gid]);
	v_cache[dst] = half(v_in[gid]);
}

/* -------------------------------------------------------------------------- */
/* 4b. Stage 2b.4 Paged KV (F16 / Q8_0 / Q4_0) writes                          */
/*     The row codecs (KV_TYPE_*, kv_pool_row_offset, kv_pack_group32,        */
/*     kv_load_elem) live in metal_common.metal and are shared with the       */
/*     Inkling 2 kernels.                                                     */
/* -------------------------------------------------------------------------- */

kernel void kv_cache_write_paged(device const float          *k_in         [[buffer(0)]],
				 device const float          *v_in         [[buffer(1)]],
				 device uchar                *k_pool       [[buffer(2)]],
				 device uchar                *v_pool       [[buffer(3)]],
				 device const uint           *block_tables [[buffer(4)]],
				 constant uint               *slot_ids     [[buffer(5)]],
				 constant uint               *positions    [[buffer(6)]],
				 constant KvWritePagedParams &p            [[buffer(7)]],
				 uint gid                                  [[thread_position_in_grid]])
{
	if (p.use_group32 != 0u) {
		const uint n_groups = p.head_dim >> 5;
		const uint stride_g = p.n_kv_heads * n_groups;
		const uint total    = p.n_tokens * stride_g;
		if (gid >= total)
			return;

		const uint tok = gid / stride_g;
		const uint rem = gid % stride_g;
		const uint kvh = rem / n_groups;
		const uint grp = rem % n_groups;
		const uint sid = (p.is_batched != 0u) ? slot_ids[tok] : p.slot_id;
		const uint pos = (p.is_batched != 0u) ? positions[tok] : (p.pos_base + tok);
		const uint blk = pos >> 4;
		const uint phys = (p.ring_blocks > 0u)
					  ? (sid * p.ring_blocks + (blk % p.ring_blocks))
					  : block_tables[ulong(sid) * ulong(p.max_blocks_per_slot) + ulong(blk)];
		const uint off_in_blk = pos & 15u;

		const ulong src_off = (ulong(tok) * ulong(p.n_kv_heads) + ulong(kvh)) * ulong(p.head_dim) +
				      ulong(grp) * 32ul;
		const ulong k_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.k_row_bytes);
		const ulong v_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.v_row_bytes);
		const ulong k_gstride = ulong(kv_group_bytes(p.kv_type_k));
		const ulong v_gstride = ulong(kv_group_bytes(p.kv_type_v));

		kv_pack_group32(p.kv_type_k, k_in + src_off, k_pool + k_row_off + ulong(grp) * k_gstride);
		kv_pack_group32(p.kv_type_v, v_in + src_off, v_pool + v_row_off + ulong(grp) * v_gstride);
		return;
	}

	/* Element-per-thread path (F16, BF16, F8_E4M3) for any head_dim > 0 */
	const uint stride_e = p.n_kv_heads * p.head_dim;
	const uint total    = p.n_tokens * stride_e;
	if (gid >= total)
		return;

	const uint tok = gid / stride_e;
	const uint rem = gid % stride_e;
	const uint kvh = rem / p.head_dim;
	const uint d   = rem % p.head_dim;
	const uint sid = (p.is_batched != 0u) ? slot_ids[tok] : p.slot_id;
	const uint pos = (p.is_batched != 0u) ? positions[tok] : (p.pos_base + tok);
	const uint blk = pos >> 4;
	const uint phys = (p.ring_blocks > 0u)
				  ? (sid * p.ring_blocks + (blk % p.ring_blocks))
				  : block_tables[ulong(sid) * ulong(p.max_blocks_per_slot) + ulong(blk)];
	const uint off_in_blk = pos & 15u;

	const ulong k_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.k_row_bytes);
	const ulong v_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.v_row_bytes);
	const float kv = k_in[gid];
	if (p.kv_type_k == KV_TYPE_F16)
		((device half *)(k_pool + k_row_off))[d] = half(kv);
	else if (p.kv_type_k == KV_TYPE_BF16)
		((device ushort *)(k_pool + k_row_off))[d] = f32_to_bf16_bits(kv);
	else
		(k_pool + k_row_off)[d] = kv_f32_to_fp8_e4m3fn(kv);

	const float vv = v_in[gid];
	if (p.kv_type_v == KV_TYPE_F16)
		((device half *)(v_pool + v_row_off))[d] = half(vv);
	else if (p.kv_type_v == KV_TYPE_BF16)
		((device ushort *)(v_pool + v_row_off))[d] = f32_to_bf16_bits(vv);
	else
		(v_pool + v_row_off)[d] = kv_f32_to_fp8_e4m3fn(vv);
}

/* -------------------------------------------------------------------------- */

#endif /* CINDER_ENGINE_METAL_NORM_ROPE_METAL */
