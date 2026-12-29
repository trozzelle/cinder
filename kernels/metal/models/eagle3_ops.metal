/*
 * Cinder: engine/kernels/eagle3_ops.metal
 *
 * Apple Silicon Metal 3.1 MSL kernels for the EAGLE-3 speculative drafter
 * (CPU reference: engine/eagle3_model.cpp):
 *   - eagle3_capture_tap    : target residual / mHC readout -> tap staging row
 *   - eagle3_head_norm_rope : in-place per-head optional RMSNorm + NeoX or interleaved RoPE
 *   - eagle3_concat_norm    : fuse RMSNorm(embed, input_ln_w) and RMSNorm(hidden, hidden_norm_w)
 *                             into contiguous [n_rows, 2 * H]
 *   - eagle3_kv_append      : append [n_rows, kv_dim] K/V into [kv_start .. kv_start + n_rows)
 *   - eagle3_causal_gqa     : online-softmax tiled causal GQA (zero dynamic TG memory)
 *   - eagle3_argmax_d2t     : on-device argmax over [draft_vocab_size] logits (-1 on non-finite)
 *                             + optional d2t lookup writing target token ID and next_tok
 *
 * Simdgroup reductions + static threadgroup memory only; zero atomics; zero
 * duplication of metal_common.metal primitives.
 */
#ifndef CINDER_ENGINE_EAGLE3_OPS_METAL
#define CINDER_ENGINE_EAGLE3_OPS_METAL

constant uint kEagle3MaxHeadDim = 256u;

inline bool e3_isfinite(float v)
{
	return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
}

inline void e3_simd_argmax_lowidx(thread float &v, thread uint &idx)
{
	#pragma unroll
	for (ushort mask = 16u; mask > 0u; mask >>= 1u) {
		const float ov = simd_shuffle_xor(v, mask);
		const uint  oi = simd_shuffle_xor(idx, mask);
		if (ov > v || (ov == v && oi < idx)) {
			v   = ov;
			idx = oi;
		}
	}
}

/*
 * Tap column block of one target layer:
 *   taps[t][col_offset + c] = hidden[t][c]
 * Grid: 1D (n_tokens * d_model).
 */
kernel void eagle3_capture_tap(device const float              *hidden [[buffer(0)]],
                               device float                    *taps   [[buffer(1)]],
                               constant Eagle3CaptureTapParams &p      [[buffer(2)]],
                               uint gid                                [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_tokens) * ulong(p.d_model);
	if (ulong(gid) >= total)
		return;
	const ulong t = ulong(gid) / ulong(p.d_model);
	const ulong c = ulong(gid) - t * ulong(p.d_model);
	taps[t * ulong(p.row_stride) + ulong(p.col_offset) + c] = hidden[gid];
}

/*
 * x[row][head][:] = rope(rmsnorm(x[row][head][:], norm_w), pos0 + row), in place.
 * Supports both NeoX (i, i + half_dim) and classic interleaved (2*i, 2*i + 1) RoPE.
 * Grid: (n_heads, n_rows, 1) threadgroups, 128 threads; head_dim <= kEagle3MaxHeadDim, even.
 */
kernel void eagle3_head_norm_rope(device float                     *x      [[buffer(0)]],
                                  device const float               *norm_w [[buffer(1)]],
                                  constant Eagle3HeadNormRopeParams &p     [[buffer(2)]],
                                  uint2 tgid                               [[threadgroup_position_in_grid]],
                                  uint  tid                                [[thread_index_in_threadgroup]],
                                  uint2 tg_dim                             [[threads_per_threadgroup]],
                                  uint  sg                                 [[simdgroup_index_in_threadgroup]],
                                  uint  lane                               [[thread_index_in_simdgroup]],
                                  uint  n_sg                               [[simdgroups_per_threadgroup]])
{
	const uint head    = tgid.x;
	const uint row     = tgid.y;
	const uint tg_size = tg_dim.x;
	if (head >= p.n_heads || p.head_dim == 0u || p.head_dim > kEagle3MaxHeadDim ||
	    (p.head_dim & 1u) != 0u)
		return;

	device float *v = x + (ulong(row) * ulong(p.n_heads) + ulong(head)) * ulong(p.head_dim);

	threadgroup float sh_v[kEagle3MaxHeadDim];
	threadgroup float sh_red[32];

	float ss = 0.0f;
	for (uint i = tid; i < p.head_dim; i += tg_size) {
		const float e = v[i];
		sh_v[i]       = e;
		ss            = fma(e, e, ss);
	}
	if (p.has_norm != 0u) {
		ss = simd_sum(ss);
		if (lane == 0u)
			sh_red[sg] = ss;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (sg == 0u) {
			const float total = simd_sum((lane < n_sg) ? sh_red[lane] : 0.0f);
			if (lane == 0u)
				sh_red[0] = rsqrt(total / float(p.head_dim) + p.eps);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const float inv = sh_red[0];
		for (uint i = tid; i < p.head_dim; i += tg_size)
			sh_v[i] = sh_v[i] * inv * norm_w[i];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint  half_dim = p.head_dim >> 1;
	const float fpos     = float(p.pos0 + row);
	for (uint i = tid; i < half_dim; i += tg_size) {
		const float freq = 1.0f / precise::pow(p.rope_theta,
						       2.0f * float(i) / float(p.head_dim));
		const float ang  = fpos * freq;
		const float c    = precise::cos(ang);
		const float s    = precise::sin(ang);
		const uint  idx0 = (p.rope_neox != 0u) ? i : (2u * i);
		const uint  idx1 = (p.rope_neox != 0u) ? (i + half_dim) : (2u * i + 1u);
		const float x0   = sh_v[idx0];
		const float x1   = sh_v[idx1];
		v[idx0]          = x0 * c - x1 * s;
		v[idx1]          = x0 * s + x1 * c;
	}
}

/*
 * Fuse RMSNorm(emb, input_ln_w) and RMSNorm(hid, hidden_norm_w) into contiguous [n_rows, 2 * H].
 * Grid: (n_rows, 2, 1) threadgroups, 256 threads.
 *   tgid.y == 0 -> RMSNorm(emb, input_ln_w)    -> out[row * 2 * H + 0 .. H - 1]
 *   tgid.y == 1 -> RMSNorm(hid, hidden_norm_w) -> out[row * 2 * H + H .. 2 * H - 1]
 */
kernel void eagle3_concat_norm(device const float              *emb           [[buffer(0)]],
                               device const float              *hid           [[buffer(1)]],
                               device const float              *input_ln_w    [[buffer(2)]],
                               device const float              *hidden_norm_w [[buffer(3)]],
                               device float                    *out           [[buffer(4)]],
                               constant Eagle3ConcatNormParams &p             [[buffer(5)]],
                               uint2 tgid                                     [[threadgroup_position_in_grid]],
                               uint  tid                                      [[thread_index_in_threadgroup]],
                               uint2 tg_dim                                   [[threads_per_threadgroup]],
                               uint  sg                                       [[simdgroup_index_in_threadgroup]],
                               uint  lane                                     [[thread_index_in_simdgroup]],
                               uint  n_sg                                     [[simdgroups_per_threadgroup]])
{
	const uint row     = tgid.x;
	const uint half_id = tgid.y;
	const uint tg_size = tg_dim.x;
	if (row >= p.n_rows || half_id >= 2u || p.H == 0u)
		return;

	device const float *src   = (half_id == 0u)
					    ? (emb + ulong(row) * ulong(p.H))
					    : (hid + ulong(row) * ulong(p.H));
	device const float *w     = (half_id == 0u) ? input_ln_w : hidden_norm_w;
	const bool          has_w = (half_id == 0u) ? (p.has_input_ln_w != 0u)
						    : (p.has_hidden_norm_w != 0u);
	device float       *dst   = out + (ulong(row) * 2ul + ulong(half_id)) * ulong(p.H);

	float ss = 0.0f;
	for (uint i = tid; i < p.H; i += tg_size) {
		const float v = src[i];
		ss            = fma(v, v, ss);
	}
	ss = simd_sum(ss);

	threadgroup float sh_sum[32];
	if (lane == 0u)
		sh_sum[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		const float val = simd_sum((lane < n_sg) ? sh_sum[lane] : 0.0f);
		if (lane == 0u)
			sh_sum[0] = rsqrt(val / float(p.H) + p.eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float inv = sh_sum[0];
	if (has_w) {
		for (uint i = tid; i < p.H; i += tg_size)
			dst[i] = src[i] * inv * w[i];
	} else {
		for (uint i = tid; i < p.H; i += tg_size)
			dst[i] = src[i] * inv;
	}
}

/*
 * Append [n_rows, kv_dim] K/V rows into linear EAGLE-3 KV cache at [kv_start .. kv_start + n_rows).
 * Grid: 1D (n_rows * kv_dim).
 */
kernel void eagle3_kv_append(device const float            *k_src   [[buffer(0)]],
                             device const float            *v_src   [[buffer(1)]],
                             device float                  *k_cache [[buffer(2)]],
                             device float                  *v_cache [[buffer(3)]],
                             constant Eagle3KvAppendParams &p       [[buffer(4)]],
                             uint gid                               [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_rows) * ulong(p.kv_dim);
	if (ulong(gid) >= total)
		return;
	const ulong dst = ulong(p.kv_start) * ulong(p.kv_dim) + ulong(gid);
	k_cache[dst]    = k_src[gid];
	v_cache[dst]    = v_src[gid];
}

/*
 * Causal GQA over EAGLE-3 KV cache [0 .. kv_start + r] using tiled online softmax.
 * Grid: (n_head, n_rows, 1) threadgroups, 256 threads; requires head_dim <= kEagle3MaxHeadDim, n_kv > 0.
 * Zero dynamic threadgroup memory regardless of k_len.
 */
kernel void eagle3_causal_gqa(device const float            *q       [[buffer(0)]],
                              device const float            *k_cache [[buffer(1)]],
                              device const float            *v_cache [[buffer(2)]],
                              device float                  *out     [[buffer(3)]],
                              constant Eagle3CausalGqaParams &p      [[buffer(4)]],
                              uint2 tgid                             [[threadgroup_position_in_grid]],
                              uint  tid                              [[thread_index_in_threadgroup]],
                              uint  sg                               [[simdgroup_index_in_threadgroup]],
                              uint  lane                             [[thread_index_in_simdgroup]],
                              uint  n_sg                             [[simdgroups_per_threadgroup]])
{
	const uint head = tgid.x;
	const uint r    = tgid.y;
	if (head >= p.n_head || r >= p.n_rows || p.head_dim == 0u ||
	    p.head_dim > kEagle3MaxHeadDim || p.n_kv == 0u)
		return;

	const uint  kh     = head / (p.n_head / p.n_kv);
	const uint  q_dim  = p.n_head * p.head_dim;
	const uint  kv_dim = p.n_kv * p.head_dim;
	const uint  k_len  = p.kv_start + r + 1u;
	const float scale  = 1.0f / precise::sqrt(float(p.head_dim));

	constexpr uint kTileK = 32u;
	threadgroup float sh_q[kEagle3MaxHeadDim];
	threadgroup float sh_scores[kTileK];
	threadgroup float sh_m_prev;
	threadgroup float sh_m_cur;
	threadgroup float sh_alpha;
	threadgroup float sh_l_acc;

	device const float *qh = q + (ulong(r) * ulong(q_dim) + ulong(head) * ulong(p.head_dim));
	for (uint d = tid; d < p.head_dim; d += 256u)
		sh_q[d] = qh[d];
	if (tid == 0u) {
		sh_m_prev = -INFINITY;
		sh_l_acc  = 0.0f;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	float acc_o = 0.0f;

	for (uint t0 = 0u; t0 < k_len; t0 += kTileK) {
		const uint tile_len = min(kTileK, k_len - t0);

		for (uint k_off = sg; k_off < tile_len; k_off += n_sg) {
			device const float *kp = k_cache + ulong(t0 + k_off) * ulong(kv_dim) +
						 ulong(kh) * ulong(p.head_dim);
			float dot = 0.0f;
			for (uint d = lane; d < p.head_dim; d += 32u)
				dot = fma(sh_q[d], kp[d], dot);
			dot = simd_sum(dot);
			if (lane == 0u)
				sh_scores[k_off] = dot * scale;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (sg == 0u) {
			const float s_val  = (lane < tile_len) ? sh_scores[lane] : -INFINITY;
			const float m_tile = simd_max(s_val);
			if (lane == 0u) {
				const float m_prev = sh_m_prev;
				const float m_new  = fmax(m_prev, m_tile);
				sh_alpha           = (m_new > -INFINITY && m_prev > -INFINITY)
							     ? precise::exp(m_prev - m_new)
							     : 0.0f;
				sh_m_prev          = m_new;
				sh_m_cur           = m_new;
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (sg == 0u) {
			const float m_cur = sh_m_cur;
			const float alpha = sh_alpha;
			const float w     = (lane < tile_len && m_cur > -INFINITY)
						    ? precise::exp(sh_scores[lane] - m_cur)
						    : 0.0f;
			if (lane < tile_len)
				sh_scores[lane] = w;
			const float l_tile = simd_sum(w);
			if (lane == 0u)
				sh_l_acc = sh_l_acc * alpha + l_tile;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		const float alpha = sh_alpha;
		if (tid < p.head_dim) {
			acc_o *= alpha;
			for (uint k_off = 0u; k_off < tile_len; k_off++) {
				device const float *vp = v_cache + ulong(t0 + k_off) * ulong(kv_dim) +
							 ulong(kh) * ulong(p.head_dim);
				acc_o = fma(sh_scores[k_off], vp[tid], acc_o);
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	if (tid < p.head_dim) {
		const float l_acc = sh_l_acc;
		out[ulong(r) * ulong(q_dim) + ulong(head) * ulong(p.head_dim) + ulong(tid)] =
			(l_acc > 0.0f) ? (acc_o / l_acc) : 0.0f;
	}
}

/*
 * On-device argmax over logits_in[0 .. draft_vocab_size - 1] with optional d2t lookup.
 * Optionally copies logits_in to logits_out[step_idx * draft_vocab_size ..].
 * Writes -1 to out_tok[step_idx] (and 0 to next_tok[0]) on any non-finite logit or
 * out-of-range mapped token ID; otherwise writes the winning target token ID to both
 * out_tok[step_idx] and next_tok[0]. Ties break to the lowest draft index.
 * Grid: (1, 1, 1) threadgroup, 256 threads.
 */
kernel void eagle3_argmax_d2t(device const float             *logits_in  [[buffer(0)]],
                              device const int               *d2t        [[buffer(1)]],
                              device int                     *out_tok    [[buffer(2)]],
                              device int                     *next_tok   [[buffer(3)]],
                              device float                   *logits_out [[buffer(4)]],
                              constant Eagle3ArgmaxD2tParams &p          [[buffer(5)]],
                              uint tid                                   [[thread_index_in_threadgroup]],
                              uint2 tg_dim                               [[threads_per_threadgroup]],
                              uint sg                                    [[simdgroup_index_in_threadgroup]],
                              uint lane                                  [[thread_index_in_simdgroup]],
                              uint n_sg                                  [[simdgroups_per_threadgroup]])
{
	const uint tg_size = tg_dim.x;
	device float *dst_logits = (p.copy_logits != 0u)
					   ? (logits_out + ulong(p.step_idx) * ulong(p.draft_vocab_size))
					   : nullptr;

	float best_v   = -INFINITY;
	uint  best_i   = 0xFFFFFFFFu;
	uint  local_nf = 0u;

	for (uint v = tid; v < p.draft_vocab_size; v += tg_size) {
		const float lg = logits_in[v];
		if (dst_logits != nullptr)
			dst_logits[v] = lg;
		if (!e3_isfinite(lg)) {
			local_nf = 1u;
		} else if (lg > best_v || (lg == best_v && v < best_i)) {
			best_v = lg;
			best_i = v;
		}
	}

	e3_simd_argmax_lowidx(best_v, best_i);
	const uint nf_any = (simd_sum(float(local_nf)) > 0.0f) ? 1u : 0u;

	threadgroup float sh_v[32];
	threadgroup uint  sh_i[32];
	threadgroup uint  sh_nf[32];
	if (lane == 0u) {
		sh_v[sg]  = best_v;
		sh_i[sg]  = best_i;
		sh_nf[sg] = nf_any;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (tid == 0u) {
		uint  any_nf = 0u;
		float bv     = -INFINITY;
		uint  bi     = 0xFFFFFFFFu;
		for (uint w = 0u; w < n_sg; w++) {
			any_nf |= sh_nf[w];
			if (sh_i[w] != 0xFFFFFFFFu &&
			    (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi) || bi == 0xFFFFFFFFu)) {
				bv = sh_v[w];
				bi = sh_i[w];
			}
		}
		int tok = -1;
		if (any_nf == 0u && bi != 0xFFFFFFFFu && bi < p.draft_vocab_size) {
			const int mapped = (p.has_d2t != 0u) ? d2t[bi] : int(bi);
			if (mapped >= 0 && uint(mapped) < p.vocab_size)
				tok = mapped;
		}
		out_tok[p.step_idx] = tok;
		next_tok[0]         = (tok >= 0) ? tok : 0;
	}
}

#endif /* CINDER_ENGINE_EAGLE3_OPS_METAL */
