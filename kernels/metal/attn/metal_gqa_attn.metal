/*
 * Cinder: kernels/metal/attn/metal_gqa_attn.metal
 *
 * Causal GQA, paged GQA, and 2-pass Split-K FlashDecoding kernels for Metal 3.1.
 */
#ifndef CINDER_ENGINE_METAL_GQA_ATTN_METAL
#define CINDER_ENGINE_METAL_GQA_ATTN_METAL

/* 5. gqa_attention: causal GQA over FP16 KV cache + optional sigmoid(gate)   */
/*    Grid: (n_heads, n_tokens, 1) threadgroups, 128 threads (4 simdgroups)   */
/*    Dynamic threadgroup(0): 4 * head_dim * sizeof(float)                    */
/* -------------------------------------------------------------------------- */

inline void gqa_attention_core(device const float *q,
			       device const half  *k_slot,
			       device const half  *v_slot,
			       device const float *gate,
			       device float       *out,
			       threadgroup float  *tg_o,
			       threadgroup float  *tg_m,
			       threadgroup float  *tg_l,
			       uint h,
			       uint t,
			       uint seq_len,
			       uint n_heads,
			       uint n_kv_heads,
			       uint hd,
			       uint has_output_gate,
			       float scale,
			       uint tid,
			       uint tg_size,
			       uint sg,
			       uint lane,
			       uint n_sg)
{
	const uint gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base    = (ulong(t) * ulong(n_heads) + ulong(h)) * ulong(hd);
	const ulong kv_stride = ulong(n_kv_heads) * ulong(hd);
	const ulong kvh_off   = ulong(kvh) * ulong(hd);
	device const float *qh = q + q_base;

	threadgroup float *my_o = tg_o + sg * hd;
	for (uint i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	for (uint s = sg; s < seq_len; s += n_sg) {
		device const half *ks = k_slot + ulong(s) * kv_stride + kvh_off;
		device const half *vs = v_slot + ulong(s) * kv_stride + kvh_off;

		float d_acc = 0.0f;
		for (uint i = lane; i < hd; i += 32u)
			d_acc = fma(qh[i], float(ks[i]), d_acc);
		const float sc = simd_sum(d_acc) * scale;

		const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
		const float w     = exp(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint i = lane; i < hd; i += 32u)
			my_o[i] = fma(w, float(vs[i]), my_o[i] * alpha);
	}

	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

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

	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

kernel void gqa_attention(device const float *q       [[buffer(0)]],
			  device const half  *k_cache [[buffer(1)]],
			  device const half  *v_cache [[buffer(2)]],
			  device const float *gate    [[buffer(3)]],
			  device float       *out     [[buffer(4)]],
			  constant AttnParams &p      [[buffer(5)]],
			  threadgroup float  *tg_o    [[threadgroup(0)]],
			  uint2 tgid                  [[threadgroup_position_in_grid]],
			  uint  tid                   [[thread_index_in_threadgroup]],
			  uint2 tg_size2              [[threads_per_threadgroup]],
			  uint  sg                    [[simdgroup_index_in_threadgroup]],
			  uint  lane                  [[thread_index_in_simdgroup]],
			  uint  n_sg                  [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_tokens)
		return;

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_attention_core(q, k_cache, v_cache, gate, out, tg_o, tg_m, tg_l,
			   h, t, p.pos + t + 1u, p.n_heads, p.n_kv_heads, p.head_dim,
			   p.has_output_gate, p.scale, tid, tg_size2.x * tg_size2.y, sg, lane, n_sg);
}

/* -------------------------------------------------------------------------- */
/* 5b. Stage 2b.4 Paged GQA Attention & 2-Pass Split-K FlashDecoding          */
/* -------------------------------------------------------------------------- */

inline void gqa_paged_block_range_accum(device const float   *qh,
					device const uchar   *k_pool,
					device const uchar   *v_pool,
					device const uint    *bt,
					threadgroup float    *tg_o,
					threadgroup float    *tg_m,
					threadgroup float    *tg_l,
					uint                  kvh,
					uint                  seq_len,
					uint                  b0,
					uint                  b1,
					uint                  min_pos,
					uint                  sid,
					uint                  ring_blocks,
					uint                  n_kv_heads,
					uint                  hd,
					uint                  kv_type_k,
					uint                  kv_type_v,
					uint                  k_row_bytes,
					uint                  v_row_bytes,
					float                 scale,
					float                 softcap,
					uint                  sg,
					uint                  lane,
					uint                  n_sg)
{
	threadgroup float *my_o = tg_o + sg * hd;
	for (uint i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	const ulong k_blk_stride = ulong(KV_BLOCK_SIZE) * ulong(k_row_bytes);
	const ulong v_blk_stride = ulong(KV_BLOCK_SIZE) * ulong(v_row_bytes);
	const bool  rot_k        = kv_type_is_rotated(kv_type_k);

	if (hd <= 512u) {
		const uint n_vec     = (hd + 31u) >> 5;
		const bool aligned32 = ((hd & 31u) == 0u);
		float q_reg[16];
		for (uint j = 0u; j < n_vec; j++) {
			const uint idx = lane + (j << 5);
			float qv = (aligned32 || idx < hd) ? qh[idx] : 0.0f;
			if (rot_k)
				qv = kv_rht32_forward_wave(qv, lane);
			q_reg[j] = qv;
		}
		for (uint b = b0; b < b1; b++) {
			const uint phys = (ring_blocks > 0u) ? (sid * ring_blocks + (b % ring_blocks)) : bt[b];
			const uint blk_start = b << 4;
			const uint blk_len = min(KV_BLOCK_SIZE, seq_len - blk_start);
			const ulong head_blk_idx = ulong(phys) * ulong(n_kv_heads) + ulong(kvh);
			device const uchar *k_blk = k_pool + head_blk_idx * k_blk_stride;
			device const uchar *v_blk = v_pool + head_blk_idx * v_blk_stride;

			for (uint off = sg; off < blk_len; off += n_sg) {
				if (blk_start + off < min_pos)
					continue;
				device const uchar *ks = k_blk + ulong(off) * ulong(k_row_bytes);
				device const uchar *vs = v_blk + ulong(off) * ulong(v_row_bytes);

				float d_acc = 0.0f;
				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						d_acc = fma(q_reg[j], kv_load_elem(kv_type_k, ks, idx), d_acc);
				}
				float sc = simd_sum(d_acc) * scale;
				if (softcap > 0.0f)
					sc = softcap * tanh(clamp(sc / softcap, -15.0f, 15.0f));

				const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
				const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
				const float w     = exp(sc - m_new);

				l_sg = l_sg * alpha + w;
				m_sg = m_new;

				for (uint j = 0u; j < n_vec; j++) {
					const uint idx = lane + (j << 5);
					if (aligned32 || idx < hd)
						my_o[idx] = fma(w, kv_load_elem(kv_type_v, vs, idx), my_o[idx] * alpha);
				}
			}
		}
	} else {
		for (uint b = b0; b < b1; b++) {
			const uint phys = (ring_blocks > 0u) ? (sid * ring_blocks + (b % ring_blocks)) : bt[b];
			const uint blk_start = b << 4;
			const uint blk_len = min(KV_BLOCK_SIZE, seq_len - blk_start);
			const ulong head_blk_idx = ulong(phys) * ulong(n_kv_heads) + ulong(kvh);
			device const uchar *k_blk = k_pool + head_blk_idx * k_blk_stride;
			device const uchar *v_blk = v_pool + head_blk_idx * v_blk_stride;

			for (uint off = sg; off < blk_len; off += n_sg) {
				if (blk_start + off < min_pos)
					continue;
				device const uchar *ks = k_blk + ulong(off) * ulong(k_row_bytes);
				device const uchar *vs = v_blk + ulong(off) * ulong(v_row_bytes);

				float d_acc = 0.0f;
				for (uint i = lane; i < hd; i += 32u) {
					float qv = qh[i];
					if (rot_k)
						qv = kv_rht32_forward_wave(qv, lane);
					d_acc = fma(qv, kv_load_elem(kv_type_k, ks, i), d_acc);
				}
				float sc = simd_sum(d_acc) * scale;
				if (softcap > 0.0f)
					sc = softcap * tanh(clamp(sc / softcap, -15.0f, 15.0f));

				const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
				const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
				const float w     = exp(sc - m_new);

				l_sg = l_sg * alpha + w;
				m_sg = m_new;

				for (uint i = lane; i < hd; i += 32u)
					my_o[i] = fma(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
			}
		}
	}

	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void gqa_attention_paged(device const float      *q            [[buffer(0)]],
				device const uchar      *k_pool       [[buffer(1)]],
				device const uchar      *v_pool       [[buffer(2)]],
				device const float      *gate         [[buffer(3)]],
				device float            *out          [[buffer(4)]],
				device const uint       *block_tables [[buffer(5)]],
				constant uint           *slot_ids     [[buffer(6)]],
				constant uint           *positions    [[buffer(7)]],
				constant AttnPagedParams &p           [[buffer(8)]],
				device const float      *sinks        [[buffer(9)]],
				device const uint       *bidir_max_k  [[buffer(10)]],
				threadgroup float       *tg_o         [[threadgroup(0)]],
				uint2 tgid                            [[threadgroup_position_in_grid]],
				uint  tid                             [[thread_index_in_threadgroup]],
				uint2 tg_size2                        [[threads_per_threadgroup]],
				uint  sg                              [[simdgroup_index_in_threadgroup]],
				uint  lane                            [[thread_index_in_simdgroup]],
				uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_items)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint hd        = p.head_dim;
	const uint sid       = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint q_pos     = (p.is_batched != 0u) ? positions[t] : (p.pos_base + t);
	const uint max_k_pos = (p.has_bidir_mask != 0u && p.is_batched == 0u)
				       ? min(max(bidir_max_k[t], q_pos), p.pos_base + p.n_items - 1u)
				       : q_pos;
	const uint seq_len   = max_k_pos + 1u;
	const uint total_blks = (seq_len + 15u) >> 4;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh = q + q_base;
	device const uint  *bt = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);

	const uint min_pos = swa_min_key_pos_metal(q_pos, p.sliding_window, p.swa_is_chunked);
	const uint b_first = min_pos >> 4;

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_paged_block_range_accum(qh, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
				    kvh, seq_len, b_first, total_blks, min_pos, sid, p.ring_blocks,
				    p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
				    p.k_row_bytes, p.v_row_bytes, p.scale, p.attn_logit_softcap,
				    sg, lane, n_sg);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}
	const bool  has_sink = (p.has_attn_sinks != 0u);
	const float sink_val = has_sink ? sinks[h] : 0.0f;
	if (has_sink) {
		m_global = have_m ? max(m_global, sink_val) : sink_val;
		have_m = true;
	}

	float l_global = has_sink ? exp(sink_val - m_global) : 0.0f;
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
				val *= sigmoid_f32(gate[q_base + ulong(i)]);
			out[q_base + ulong(i)] = val;
		}
	} else {
		for (uint i = tid; i < hd; i += tg_size) {
			float acc = 0.0f;
			for (uint k = 0u; k < n_sg; k++)
				acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
			float val = acc * inv_l;
			if (p.has_output_gate != 0u)
				val *= sigmoid_f32(gate[q_base + ulong(i)]);
			out[q_base + ulong(i)] = val;
		}
	}
}

kernel void gqa_attention_paged_splitk(device const float      *q            [[buffer(0)]],
				       device const uchar      *k_pool       [[buffer(1)]],
				       device const uchar      *v_pool       [[buffer(2)]],
				       device const uint       *block_tables [[buffer(3)]],
				       constant uint           *slot_ids     [[buffer(4)]],
				       constant uint           *positions    [[buffer(5)]],
				       device float            *o_out        [[buffer(6)]],
				       device float2           *ml_out       [[buffer(7)]],
				       constant AttnPagedParams &p           [[buffer(8)]],
				       device const uint       *bidir_max_k  [[buffer(9)]],
				       threadgroup float       *tg_o         [[threadgroup(0)]],
				       uint3 tgid                            [[threadgroup_position_in_grid]],
				       uint  tid                             [[thread_index_in_threadgroup]],
				       uint3 tg_size3                        [[threads_per_threadgroup]],
				       uint  sg                              [[simdgroup_index_in_threadgroup]],
				       uint  lane                            [[thread_index_in_simdgroup]],
				       uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint h     = tgid.x;
	const uint t     = tgid.y;
	const uint split = tgid.z;
	if (h >= p.n_heads || t >= p.n_items || split >= p.n_splits)
		return;

	const uint sid       = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint q_pos     = (p.is_batched != 0u) ? positions[t] : (p.pos_base + t);
	const uint max_k_pos = (p.has_bidir_mask != 0u && p.is_batched == 0u)
				       ? min(max(bidir_max_k[t], q_pos), p.pos_base + p.n_items - 1u)
				       : q_pos;
	const uint seq_len        = max_k_pos + 1u;
	const uint total_blks     = (seq_len + 15u) >> 4;
	const uint min_pos        = swa_min_key_pos_metal(q_pos, p.sliding_window, p.swa_is_chunked);
	const uint b_first        = min_pos >> 4;
	const uint n_active       = total_blks - b_first;
	const uint blks_per_split = (n_active + p.n_splits - 1u) / p.n_splits;
	const uint b0             = b_first + split * blks_per_split;
	const ulong split_idx     = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.n_splits) + ulong(split);

	if (b0 >= total_blks) {
		if (tid == 0u)
			ml_out[split_idx] = float2(-INFINITY, 0.0f);
		return;
	}

	const uint b1        = min(total_blks, b0 + blks_per_split);
	const uint tg_size   = tg_size3.x * tg_size3.y * tg_size3.z;
	const uint hd        = p.head_dim;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh = q + q_base;
	device const uint  *bt = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_paged_block_range_accum(qh, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
				    kvh, seq_len, b0, b1, min_pos, sid, p.ring_blocks,
				    p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
				    p.k_row_bytes, p.v_row_bytes, p.scale, p.attn_logit_softcap,
				    sg, lane, n_sg);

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

kernel void gqa_splitk_reduce(device const float             *o_in  [[buffer(0)]],
			      device const float2            *ml_in [[buffer(1)]],
			      device const float             *gate  [[buffer(2)]],
			      device float                   *out   [[buffer(3)]],
			      constant AttnSplitKReduceParams &p    [[buffer(4)]],
			      device const float             *sinks [[buffer(5)]],
			      uint2 tgid                            [[threadgroup_position_in_grid]],
			      uint  tid                             [[thread_index_in_threadgroup]],
			      uint2 tg_size2                        [[threads_per_threadgroup]],
			      uint  sg                              [[simdgroup_index_in_threadgroup]],
			      uint  lane                            [[thread_index_in_simdgroup]],
			      uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_items || p.n_splits == 0u || p.n_splits > 32u)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint n_splits  = p.n_splits;
	const uint hd        = p.head_dim;
	const ulong head_idx = ulong(t) * ulong(p.n_heads) + ulong(h);
	const ulong ml_base  = head_idx * ulong(n_splits);

	threadgroup float2 sh_ml[32];
	if (tid < n_splits)
		sh_ml[tid] = ml_in[ml_base + ulong(tid)];
	threadgroup_barrier(mem_flags::mem_threadgroup);

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint s = 0u; s < n_splits; s++) {
		if (sh_ml[s].y > 0.0f) {
			m_global = have_m ? max(m_global, sh_ml[s].x) : sh_ml[s].x;
			have_m = true;
		}
	}
	const bool  has_sink = (p.has_attn_sinks != 0u);
	const float sink_val = has_sink ? sinks[h] : 0.0f;
	if (has_sink) {
		m_global = have_m ? max(m_global, sink_val) : sink_val;
		have_m = true;
	}

	float w_s[32];
	float l_sum = has_sink ? exp(sink_val - m_global) : 0.0f;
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
	const ulong q_base = head_idx * ulong(hd);

	if (kv_type_is_rotated(p.kv_type_v)) {
		const uint n_grp = hd >> 5;
		for (uint g = sg; g < n_grp; g += n_sg) {
			const uint d = (g << 5) + lane;
			float acc = 0.0f;
			for (uint s = 0u; s < n_splits; s++) {
				if (w_s[s] > 0.0f) {
					const ulong o_off = (ml_base + ulong(s)) * ulong(hd) + ulong(d);
					acc = fma(o_in[o_off], w_s[s], acc);
				}
			}
			float val = kv_rht32_inverse_wave(acc * inv_l, lane);
			if (p.has_output_gate != 0u)
				val *= sigmoid_f32(gate[q_base + ulong(d)]);
			out[q_base + ulong(d)] = val;
		}
	} else {
		for (uint d = tid; d < hd; d += tg_size) {
			float acc = 0.0f;
			for (uint s = 0u; s < n_splits; s++) {
				if (w_s[s] > 0.0f) {
					const ulong o_off = (ml_base + ulong(s)) * ulong(hd) + ulong(d);
					acc = fma(o_in[o_off], w_s[s], acc);
				}
			}
			float val = acc * inv_l;
			if (p.has_output_gate != 0u)
				val *= sigmoid_f32(gate[q_base + ulong(d)]);
			out[q_base + ulong(d)] = val;
		}
	}
}

#endif /* CINDER_ENGINE_METAL_GQA_ATTN_METAL */
