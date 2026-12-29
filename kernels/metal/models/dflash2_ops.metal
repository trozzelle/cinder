/*
 * Cinder: engine/kernels/dflash2_ops.metal
 *
 * Apple Silicon Metal 3.1 MSL kernels for the DFlash2 parallel block-diffusion
 * speculative drafter (CPU reference: engine/dflash2_model.cpp):
 *   dflash2_capture_tap       target residual / mHC readout -> tap staging row
 *   dflash2_head_norm_rope    in-place per-head optional RMSNorm + NeoX RoPE
 *   dflash2_ring_store        scatter RoPE'd context K / V into the KV ring
 *   dflash2_causal_conv       one side of the linear DFlashGroupedConv
 *   dflash2_sw_gqa_attn       sliding-window GQA over ring + draft block
 *   dflash2_selector_topk     per-position top-K of raw backbone logits
 *   dflash2_selector_greedy   anchor-seeded greedy bilinear candidate walk
 *
 * Simdgroup reductions + threadgroup memory only, zero atomics, zero
 * duplication of metal_common.metal primitives.
 */
#ifndef CINDER_ENGINE_DFLASH2_OPS_METAL
#define CINDER_ENGINE_DFLASH2_OPS_METAL

constant uint kDflash2MaxHeadDim = 256u;
constant uint kDflash2MaxTopK    = 32u;

inline bool d2_isfinite(float v)
{
	return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
}

inline void d2_simd_argmax_lowidx(thread float &v, thread uint &idx)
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
 */
kernel void dflash2_capture_tap(device const float              *hidden [[buffer(0)]],
                                device float                    *taps   [[buffer(1)]],
                                constant Dflash2CaptureTapParams &p     [[buffer(2)]],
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
 * x[row][head][:] = rope_neox(rmsnorm(x[row][head][:], norm_w), pos0 + row), in place.
 * Grid: (n_heads, n_rows, 1) threadgroups, 128 threads; head_dim <= kDflash2MaxHeadDim, even.
 */
kernel void dflash2_head_norm_rope(device float                      *x      [[buffer(0)]],
                                   device const float                *norm_w [[buffer(1)]],
                                   constant Dflash2HeadNormRopeParams &p     [[buffer(2)]],
                                   uint2 tgid                                [[threadgroup_position_in_grid]],
                                   uint  tid                                 [[thread_index_in_threadgroup]],
                                   uint2 tg_dim                              [[threads_per_threadgroup]],
                                   uint  sg                                  [[simdgroup_index_in_threadgroup]],
                                   uint  lane                                [[thread_index_in_simdgroup]],
                                   uint  n_sg                                [[simdgroups_per_threadgroup]])
{
	const uint head    = tgid.x;
	const uint row     = tgid.y;
	const uint tg_size = tg_dim.x;
	if (head >= p.n_heads)
		return;

	device float *v = x + (ulong(row) * ulong(p.n_heads) + ulong(head)) * ulong(p.head_dim);

	threadgroup float sh_v[kDflash2MaxHeadDim];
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
				sh_red[0] = 1.0f / precise::sqrt(total / float(p.head_dim) + p.eps);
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
		const float x0   = sh_v[i];
		const float x1   = sh_v[i + half_dim];
		v[i]             = x0 * c - x1 * s;
		v[i + half_dim]  = x0 * s + x1 * c;
	}
}

/* Scatter n_rows K / V rows (already RoPE'd) into the ring: absolute position pos lives in slot pos % kv_cap. */
kernel void dflash2_ring_store(device const float            *k_src  [[buffer(0)]],
                               device const float            *v_src  [[buffer(1)]],
                               device float                  *ring_k [[buffer(2)]],
                               device float                  *ring_v [[buffer(3)]],
                               constant Dflash2RingStoreParams &p    [[buffer(4)]],
                               uint gid                              [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_rows) * ulong(p.kv_dim);
	if (ulong(gid) >= total)
		return;
	const uint  row  = uint(ulong(gid) / ulong(p.kv_dim));
	const uint  col  = uint(ulong(gid) - ulong(row) * ulong(p.kv_dim));
	const ulong slot = ulong((p.first_pos + row) % p.kv_cap);
	const ulong dst  = slot * ulong(p.kv_dim) + ulong(col);
	ring_k[dst]      = k_src[gid];
	ring_v[dst]      = v_src[gid];
}

/*
 * One side of the linear DFlashGroupedConv of the draft block rows:
 *   out[t][c] = sum_{k = 0 .. min(taps - 1, t)} (base[side][k][c] + coeffs[t][side][k][c / group_size]) * src[t - k][c]
 * Grid: (ceil(hidden / 256), block_rows, 1) threadgroups, (256, 1, 1) threads. Out-of-place: src != out.
 */
kernel void dflash2_causal_conv(device const float             *src    [[buffer(0)]],
                                device const float             *coeffs [[buffer(1)]],
                                device const float             *base   [[buffer(2)]],
                                device float                   *out    [[buffer(3)]],
                                constant Dflash2CausalConvParams &p    [[buffer(4)]],
                                uint2 gid                              [[thread_position_in_grid]])
{
	const uint c = gid.x;
	const uint t = gid.y;
	if (c >= p.hidden)
		return;
	const ulong n_groups = (ulong(p.hidden) + ulong(p.group_size) - 1ul) / ulong(p.group_size);
	const ulong g        = ulong(c) / ulong(p.group_size);
	device const float *cf = coeffs + ulong(t) * 2ul * ulong(p.taps) * n_groups +
				 ulong(p.side) * ulong(p.taps) * n_groups + g;
	device const float *bs = base + ulong(p.side) * ulong(p.taps) * ulong(p.hidden) + ulong(c);

	float acc = 0.0f;
	for (uint k = 0u; k < p.taps && k <= t; k++) {
		const float kv = bs[ulong(k) * ulong(p.hidden)] + cf[ulong(k) * n_groups];
		acc            = fma(kv, src[ulong(t - k) * ulong(p.hidden) + ulong(c)], acc);
	}
	out[ulong(t) * ulong(p.hidden) + ulong(c)] = acc;
}

/*
 * Sliding-window GQA of one draft-block row b and head.
 * Grid: (n_head, block_rows, 1) threadgroups, (256, 1, 1) threads; head_dim <= kDflash2MaxHeadDim.
 * Dynamic threadgroup memory [[threadgroup(0)]] holds (win_len + block_rows) floats for scores.
 */
kernel void dflash2_sw_gqa_attn(device const float             *q         [[buffer(0)]],
                                device const float             *k_blk     [[buffer(1)]],
                                device const float             *v_blk     [[buffer(2)]],
                                device const float             *ring_k    [[buffer(3)]],
                                device const float             *ring_v    [[buffer(4)]],
                                device float                   *out       [[buffer(5)]],
                                constant Dflash2SwGqaAttnParams &p        [[buffer(6)]],
                                threadgroup float              *sh_scores [[threadgroup(0)]],
                                uint2 tgid                                [[threadgroup_position_in_grid]],
                                uint  tid                                 [[thread_index_in_threadgroup]],
                                uint2 tg_dim                              [[threads_per_threadgroup]],
                                uint  sg                                  [[simdgroup_index_in_threadgroup]],
                                uint  lane                                [[thread_index_in_simdgroup]],
                                uint  n_sg                                [[simdgroups_per_threadgroup]])
{
	const uint head    = tgid.x;
	const uint b       = tgid.y;
	const uint tg_size = tg_dim.x;
	if (head >= p.n_head || b >= p.block_rows)
		return;

	const uint kh            = head / (p.n_head / p.n_kv);
	const uint q_dim         = p.n_head * p.head_dim;
	const uint kv_dim        = p.n_kv * p.head_dim;
	const uint ctx_end       = p.win_len + b + 1u;
	const uint ctx_skip      = (p.sliding_window > 0u && ctx_end > p.sliding_window)
					   ? min(p.win_len, ctx_end - p.sliding_window)
					   : 0u;
	const uint row_win_start = p.win_start + ctx_skip;
	const uint row_win_len   = p.win_len - ctx_skip;
	const uint total         = row_win_len + ((p.is_causal != 0u) ? (b + 1u) : p.block_rows);

	threadgroup float sh_q[kDflash2MaxHeadDim];
	threadgroup float sh_red[32];

	device const float *qh = q + ulong(b) * ulong(q_dim) + ulong(head) * ulong(p.head_dim);
	for (uint d = tid; d < p.head_dim; d += tg_size)
		sh_q[d] = qh[d];
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float scale = 1.0f / precise::sqrt(float(p.head_dim));
	for (uint idx = sg; idx < total; idx += n_sg) {
		device const float *kp = (idx < row_win_len)
						 ? ring_k + ulong((row_win_start + idx) % p.kv_cap) * ulong(kv_dim)
						 : k_blk + ulong(idx - row_win_len) * ulong(kv_dim);
		kp += ulong(kh) * ulong(p.head_dim);
		float dot = 0.0f;
		for (uint d = lane; d < p.head_dim; d += 32u)
			dot = fma(sh_q[d], kp[d], dot);
		dot = simd_sum(dot);
		if (lane == 0u)
			sh_scores[idx] = dot * scale;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	float m = -INFINITY;
	for (uint idx = tid; idx < total; idx += tg_size)
		m = fmax(m, sh_scores[idx]);
	m = simd_max(m);
	if (lane == 0u)
		sh_red[sg] = m;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float mx = sh_red[0];
	for (uint w = 1u; w < n_sg; w++)
		mx = fmax(mx, sh_red[w]);

	float s = 0.0f;
	for (uint idx = tid; idx < total; idx += tg_size) {
		const float e  = precise::exp(sh_scores[idx] - mx);
		sh_scores[idx] = e;
		s += e;
	}
	s = simd_sum(s);
	if (lane == 0u)
		sh_red[16u + sg] = s;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float denom = 0.0f;
	for (uint w = 0u; w < n_sg; w++)
		denom += sh_red[16u + w];
	const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

	for (uint d = tid; d < p.head_dim; d += tg_size) {
		float acc = 0.0f;
		for (uint idx = 0u; idx < total; idx++) {
			device const float *vp = (idx < row_win_len)
							 ? ring_v + ulong((row_win_start + idx) % p.kv_cap) * ulong(kv_dim)
							 : v_blk + ulong(idx - row_win_len) * ulong(kv_dim);
			acc = fma(sh_scores[idx], vp[ulong(kh) * ulong(p.head_dim) + ulong(d)], acc);
		}
		out[ulong(b) * ulong(q_dim) + ulong(head) * ulong(p.head_dim) + ulong(d)] = acc * inv;
	}
}

/*
 * Per draft position: the K best tokens of the raw backbone logits by (logit descending, id ascending).
 * Grid: (n_draft, 1, 1) threadgroups, (256, 1, 1) threads; K <= kDflash2MaxTopK <= V.
 */
kernel void dflash2_selector_topk(device const float                 *logits     [[buffer(0)]],
                                  device int                         *topk_ids   [[buffer(1)]],
                                  device float                       *topk_unary [[buffer(2)]],
                                  device int                         *out_tokens [[buffer(3)]],
                                  constant Dflash2SelectorTopkParams &p          [[buffer(4)]],
                                  uint tgid                                      [[threadgroup_position_in_grid]],
                                  uint tid                                       [[thread_index_in_threadgroup]],
                                  uint tg_size                                   [[threads_per_threadgroup]],
                                  uint sg                                        [[simdgroup_index_in_threadgroup]],
                                  uint lane                                      [[thread_index_in_simdgroup]],
                                  uint n_sg                                      [[simdgroups_per_threadgroup]])
{
	const uint pos_i        = tgid;
	device const float *row = logits + ulong(pos_i) * ulong(p.V);

	threadgroup float sh_f[32];
	threadgroup uint  sh_i[32];
	threadgroup uint  sh_nf[32];
	threadgroup float sh_prev_v;
	threadgroup uint  sh_prev_i;
	threadgroup uint  sh_row_nf;

	if (tid == 0u) {
		sh_prev_v = INFINITY;
		sh_prev_i = 0u;
		sh_row_nf = 0u;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint k = 0u; k < p.K; k++) {
		const float prev_v   = sh_prev_v;
		const uint  prev_i   = sh_prev_i;
		float       best_v   = -INFINITY;
		uint        best_i   = 0xFFFFFFFFu;
		uint        local_nf = 0u;
		for (uint v = tid; v < p.V; v += tg_size) {
			const float lg = row[v];
			if (k == 0u && !d2_isfinite(lg))
				local_nf = 1u;
			const bool after = (k == 0u) || (lg < prev_v) || (lg == prev_v && v > prev_i);
			if (after && d2_isfinite(lg) && (lg > best_v || (lg == best_v && v < best_i))) {
				best_v = lg;
				best_i = v;
			}
		}
		d2_simd_argmax_lowidx(best_v, best_i);
		if (k == 0u) {
			const uint nf_sum = simd_sum(local_nf);
			if (lane == 0u)
				sh_nf[sg] = (nf_sum > 0u) ? 1u : 0u;
		}
		if (lane == 0u) {
			sh_f[sg] = best_v;
			sh_i[sg] = best_i;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (tid == 0u) {
			if (k == 0u) {
				uint any_nf = 0u;
				for (uint w = 0u; w < n_sg; w++)
					any_nf |= sh_nf[w];
				sh_row_nf = any_nf;
			}
			float bv = sh_f[0];
			uint  bi = sh_i[0];
			for (uint w = 1u; w < n_sg; w++) {
				if (sh_f[w] > bv || (sh_f[w] == bv && sh_i[w] < bi)) {
					bv = sh_f[w];
					bi = sh_i[w];
				}
			}
			const bool bad_row = (sh_row_nf != 0u) || (k == 0u && bi == 0xFFFFFFFFu);
			if (bad_row) {
				topk_ids[ulong(pos_i) * ulong(p.K) + ulong(k)]   = (k == 0u) ? -1 : 0;
				topk_unary[ulong(pos_i) * ulong(p.K) + ulong(k)] = -INFINITY;
				if (k == 0u)
					out_tokens[pos_i] = -1;
				sh_prev_v = -INFINITY;
				sh_prev_i = 0u;
			} else {
				if (bi == 0xFFFFFFFFu) {
					bi = 0u;
					bv = -INFINITY;
				}
				topk_ids[ulong(pos_i) * ulong(p.K) + ulong(k)]   = int(bi);
				topk_unary[ulong(pos_i) * ulong(p.K) + ulong(k)] = bv;
				if (k == 0u)
					out_tokens[pos_i] = int(bi);
				sh_prev_v = bv;
				sh_prev_i = bi;
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

/* sum_r pred_cb[pred_tok][r] * hp[r] * succ_cb[succ_tok][r]; every lane of the simdgroup calls it. */
inline float d2_bilinear(device const ushort *pred_cb,
                         device const ushort *succ_cb,
                         device const float  *hp,
                         uint                 pred_tok,
                         uint                 succ_tok,
                         uint                 R,
                         uint                 lane)
{
	device const ushort *pr = pred_cb + ulong(pred_tok) * ulong(R);
	device const ushort *su = succ_cb + ulong(succ_tok) * ulong(R);
	float acc = 0.0f;
	for (uint r = lane; r < R; r += 32u)
		acc += f16_bits_to_f32(pr[r]) * hp[r] * f16_bits_to_f32(su[r]);
	return simd_sum(acc);
}

/*
 * Candidate selector (CandidateSelector.greedy_path): anchor-seeded greedy bilinear walk.
 * Grid: (1, 1, 1) threadgroup, (256, 1, 1) threads; K <= kDflash2MaxTopK.
 */
kernel void dflash2_selector_greedy(device const int                    *topk_ids   [[buffer(0)]],
                                    device const float                  *topk_unary [[buffer(1)]],
                                    device const float                  *proj_h     [[buffer(2)]],
                                    device const ushort                 *pred_cb    [[buffer(3)]],
                                    device const ushort                 *succ_cb    [[buffer(4)]],
                                    device int                          *out_tokens [[buffer(5)]],
                                    constant Dflash2SelectorGreedyParams &p         [[buffer(6)]],
                                    uint tid                                        [[thread_index_in_threadgroup]],
                                    uint sg                                         [[simdgroup_index_in_threadgroup]],
                                    uint lane                                       [[thread_index_in_simdgroup]],
                                    uint n_sg                                       [[simdgroups_per_threadgroup]])
{
	threadgroup float sh_score[kDflash2MaxTopK];
	threadgroup uint  sh_pred;

	if (tid == 0u)
		sh_pred = p.anchor_token;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint pos_i = 0u; pos_i < p.n_draft; pos_i++) {
		device const float *hp  = proj_h + ulong(pos_i) * ulong(p.R);
		device const int   *ids = topk_ids + ulong(pos_i) * ulong(p.K);
		if (ids[0] < 0) {
			if (tid == 0u)
				out_tokens[pos_i] = -1;
			threadgroup_barrier(mem_flags::mem_threadgroup);
			continue;
		}
		const uint pred = sh_pred;
		for (uint j = sg; j < p.K; j += n_sg) {
			const float sc = d2_bilinear(pred_cb, succ_cb, hp, pred, uint(ids[j]), p.R, lane);
			if (lane == 0u)
				sh_score[j] = topk_unary[ulong(pos_i) * ulong(p.K) + ulong(j)] + sc;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (tid == 0u) {
			uint  best_j = 0u;
			float best_s = -INFINITY;
			for (uint j = 0u; j < p.K; j++) {
				if (sh_score[j] > best_s) {
					best_s = sh_score[j];
					best_j = j;
				}
			}
			const int tok     = ids[best_j];
			out_tokens[pos_i] = tok;
			sh_pred           = uint(tok);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

#endif /* CINDER_ENGINE_DFLASH2_OPS_METAL */
