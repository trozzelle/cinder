/*
 * Cinder: engine/kernels/inkling2_ops.metal
 *
 * Inkling 2 (inkling2_loop) architecture kernels. FP32 math throughout (precise
 * exp / tanh / sqrt / log), numerically equivalent to the CPU reference backend:
 *
 *   ink2_mix            depth attention residual (AttnRes): softmax mix of the block
 *                       states plus the normalized current residual, optional fused
 *                       RMS norm; also the cross-pass message mix and the final mix
 *   ink2_ctrl_concat    [norm(cur); norm(message)] controller input
 *   ink2_ctrl_apply     cur - tanh(forget) * cur + tanh(gain) * message, then RMS norm
 *   ink2_conv           causal depthwise short convolution with residual, carried
 *                       history and optional dynamic (token-dependent) taps
 *   ink2_qkrv_prep      per-head L2 clips, log-scaled positions, V RMS norm, K / V rounded into the
 *                       cache row format (F16, Q8_0 or Q4_0)
 *   ink2_attention      relative-bias + per-token sink attention with sigmoid output gate; keys are
 *                       dequantized on read from the paged visit cache or the chunk's staged rows
 *   ink2_kv_commit      copies a chunk's staged K / V rows into the paged visit cache
 *   ink2_router         sigmoid routing with selection bias and folded expert scales
 *   ink2_softcap        tanh logit softcap
 *   ink2_copy_f32       FP32 copy
 *
 * No quantized-weight decode lives here: matrices go through the format-owned
 * quant_<fmt>.metal kernels (matmul_*, moe_gate_up_situ_*, moe_down_weighted_reduce_*).
 */
#ifndef CINDER_ENGINE_INKLING2_OPS_METAL
#define CINDER_ENGINE_INKLING2_OPS_METAL

constant uint INK2_MIX_THREADS = 256u;
constant uint INK2_MAX_STATES  = 16u; /* block states + the current residual (<= INK2_MAX_STATES - 1 blocks) */
constant uint INK2_MAX_CONV    = 8u;  /* short-convolution taps */
constant uint INK2_ATT_SG      = 8u;  /* simdgroups per attention threadgroup */
constant uint INK2_ATT_MAX_HD  = 256u;
constant uint INK2_ATT_MAX_VPL = 2u;  /* float4 head-dim chunks per lane: INK2_ATT_MAX_HD / 128 */
constant uint INK2_ATT_MAX_REL = 64u; /* relative-state channels per head */
constant float INK2_NEG_BIG    = 1.0e30f; /* magnitude of the softmax max of a part that has seen no key */
constant uint INK2_ROUTER_LANES = 16u; /* experts per lane: up to 32 * 16 = 512 experts */

/* Sum of one value per thread over the threadgroup; scratch holds >= 32 floats. */
inline float ink2_tg_sum(float v, threadgroup float *scratch, uint sg, uint lane, uint n_sg)
{
	v = simd_sum(v);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (lane == 0u)
		scratch[sg] = v;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float tot = 0.0f;
	for (uint g = 0u; g < n_sg; g++)
		tot += scratch[g];
	return tot;
}

inline float ink2_sigmoid(float x)
{
	return 1.0f / (1.0f + precise::exp(-x));
}

kernel void ink2_copy_f32(device const float *src [[buffer(0)]],
			  device float       *dst [[buffer(1)]],
			  constant ElemParams &p  [[buffer(2)]],
			  uint gid                [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] = src[gid];
}

/*
 * ink2_copy_bank: coalesced copy of n_blocks strided [count] slices in one dispatch.
 *   Grid: (count, n_blocks, 1) threads; dst[b * dst_stride + i] = src[b * src_stride + i].
 */
kernel void ink2_copy_bank(device const float          *src [[buffer(0)]],
			   device float                *dst [[buffer(1)]],
			   constant Ink2CopyBankParams &p   [[buffer(2)]],
			   uint2 gid                        [[thread_position_in_grid]])
{
	const uint i = gid.x;
	const uint b = gid.y;
	if (i >= p.count || b >= p.n_blocks)
		return;
	dst[ulong(b) * p.dst_stride + ulong(i)] = src[ulong(b) * p.src_stride + ulong(i)];
}

/* -------------------------------------------------------------------------- */
/* ink2_mix                                                                   */
/*   Grid: (nq, n) threadgroups, INK2_MIX_THREADS threads.                    */
/*   out[qi][t] = sum_j softmax_j(q_qi . s_j / sqrt(d)) s_j over the nb block */
/*   states s_j = blocks[j][tok_off + t] and s_nb = norm(cur[tok_off + t]).   */
/* -------------------------------------------------------------------------- */

kernel void ink2_mix(device const float  *blocks  [[buffer(0)]],
		     device const float  *cur     [[buffer(1)]],
		     device const float  *queries [[buffer(2)]],
		     device const float  *norm_w  [[buffer(3)]],
		     device float        *out     [[buffer(4)]],
		     constant Ink2MixParams &p    [[buffer(5)]],
		     uint2 tgid                   [[threadgroup_position_in_grid]],
		     uint  tid                    [[thread_index_in_threadgroup]],
		     uint  sg                     [[simdgroup_index_in_threadgroup]],
		     uint  lane                   [[thread_index_in_simdgroup]],
		     uint  n_sg                   [[simdgroups_per_threadgroup]])
{
	const uint tg_size = INK2_MIX_THREADS;
	const uint qi = tgid.x;
	const uint t  = tgid.y;
	if (qi >= p.nq || t >= p.n)
		return;
	const uint d  = p.d;
	const uint nb = p.nb;
	const ulong row = ulong(p.tok_off + t) * ulong(d);
	device const float *x  = cur + row;
	device const float *bt = blocks + row;
	device const float *q  = queries + ulong(qi) * ulong(d);

	threadgroup float part[(INK2_MIX_THREADS / 32u) * (INK2_MAX_STATES + 2u)];
	threadgroup float res[INK2_MAX_STATES + 2u];

	float ss = 0.0f;
	float dotx = 0.0f;
	float dots[INK2_MAX_STATES];
	for (uint j = 0u; j < INK2_MAX_STATES; j++)
		dots[j] = 0.0f;
	for (uint i = tid; i < d; i += tg_size) {
		const float xv = x[i];
		const float qv = q[i];
		ss   = fma(xv, xv, ss);
		dotx = fma(qv, xv, dotx);
		for (uint j = 0u; j < nb; j++)
			dots[j] = fma(qv, bt[ulong(j) * p.slot_stride + i], dots[j]);
	}

	const uint ns = nb + 2u; /* ss, one dot per block, dot with cur */
	for (uint s = 0u; s < ns; s++) {
		float v = (s == 0u) ? ss : ((s == ns - 1u) ? dotx : dots[s - 1u]);
		v = simd_sum(v);
		if (lane == 0u)
			part[sg * (INK2_MAX_STATES + 2u) + s] = v;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (tid < ns) {
		float v = 0.0f;
		for (uint g = 0u; g < n_sg; g++)
			v += part[g * (INK2_MAX_STATES + 2u) + tid];
		res[tid] = v;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float inv = 1.0f / precise::sqrt(res[0] / float(d) + p.mix_eps);
	float pj[INK2_MAX_STATES];
	float mx = -INFINITY;
	for (uint j = 0u; j <= nb; j++) {
		const float dv = (j < nb) ? res[1u + j] : res[nb + 1u] * inv;
		pj[j] = dv * p.scale;
		mx = max(mx, pj[j]);
	}
	float den = 0.0f;
	for (uint j = 0u; j <= nb; j++) {
		pj[j] = precise::exp(pj[j] - mx);
		den += pj[j];
	}
	for (uint j = 0u; j <= nb; j++)
		pj[j] = pj[j] / den;

	device float *o = out + (ulong(qi) * ulong(p.n) + ulong(t)) * ulong(d);
	float ss2 = 0.0f;
	for (uint i = tid; i < d; i += tg_size) {
		float acc = 0.0f;
		for (uint j = 0u; j < nb; j++)
			acc = fma(pj[j], bt[ulong(j) * p.slot_stride + i], acc);
		acc = fma(pj[nb], x[i] * inv, acc);
		o[i] = acc;
		ss2 = fma(acc, acc, ss2);
	}
	if (p.fuse_norm != 0u) {
		const float tot = ink2_tg_sum(ss2, part, sg, lane, n_sg);
		const float inv2 = 1.0f / precise::sqrt(tot / float(d) + p.norm_eps);
		device const float *w = norm_w + ulong(qi) * ulong(d);
		for (uint i = tid; i < d; i += tg_size)
			o[i] = o[i] * inv2 * w[i];
	}
}

/* -------------------------------------------------------------------------- */
/* Message controllers                                                        */
/*   ink2_ctrl_concat: Grid (n, nj), g[j][t] = [norm(cur_j[t]); norm(msg_j[t])]*/
/*   ink2_ctrl_apply:  Grid (n, 1),  out[t] = rmsnorm(cur - tanh(forget) * cur */
/*                                    + tanh(gain) * msg) * norm_w             */
/* -------------------------------------------------------------------------- */

kernel void ink2_ctrl_concat(device const float *cur [[buffer(0)]],
			     device const float *msg [[buffer(1)]],
			     device float       *g   [[buffer(2)]],
			     constant Ink2CtrlParams &p [[buffer(3)]],
			     uint2 tgid              [[threadgroup_position_in_grid]],
			     uint  tid               [[thread_index_in_threadgroup]],
			     uint  sg                [[simdgroup_index_in_threadgroup]],
			     uint  lane              [[thread_index_in_simdgroup]],
			     uint  n_sg              [[simdgroups_per_threadgroup]])
{
	const uint tg_size = INK2_MIX_THREADS;
	const uint t = tgid.x;
	const uint j = tgid.y;
	if (t >= p.n || j >= p.nj)
		return;
	const uint d = p.d;
	device const float *c = cur + ulong(j) * ulong(p.cur_stride) + ulong(t) * ulong(d);
	device const float *m = msg + ulong(j) * ulong(p.msg_stride) + ulong(t) * ulong(d);
	device float *o = g + (ulong(j) * ulong(p.n) + ulong(t)) * 2ul * ulong(d);

	threadgroup float scratch[32];
	float ssc = 0.0f;
	float ssm = 0.0f;
	for (uint i = tid; i < d; i += tg_size) {
		ssc = fma(c[i], c[i], ssc);
		ssm = fma(m[i], m[i], ssm);
	}
	ssc = ink2_tg_sum(ssc, scratch, sg, lane, n_sg);
	ssm = ink2_tg_sum(ssm, scratch, sg, lane, n_sg);
	const float ic = 1.0f / precise::sqrt(ssc / float(d) + p.eps);
	const float im = 1.0f / precise::sqrt(ssm / float(d) + p.eps);
	for (uint i = tid; i < d; i += tg_size) {
		o[i]     = c[i] * ic;
		o[d + i] = m[i] * im;
	}
}

kernel void ink2_ctrl_apply(device const float *cur    [[buffer(0)]],
			    device const float *msg    [[buffer(1)]],
			    device const float *gain   [[buffer(2)]],
			    device const float *forget [[buffer(3)]],
			    device const float *norm_w [[buffer(4)]],
			    device float       *out    [[buffer(5)]],
			    constant Ink2CtrlParams &p [[buffer(6)]],
			    uint  t_row                [[threadgroup_position_in_grid]],
			    uint  tid                  [[thread_index_in_threadgroup]],
			    uint  tg_size              [[threads_per_threadgroup]],
			    uint  sg                   [[simdgroup_index_in_threadgroup]],
			    uint  lane                 [[thread_index_in_simdgroup]],
			    uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	if (t_row >= p.n)
		return;
	const uint d = p.d;
	const ulong off = ulong(t_row) * ulong(d);
	device const float *c  = cur + off;
	device const float *m  = msg + off;
	device const float *ga = gain + off;
	device const float *fo = forget + off;
	device float *o = out + off;

	threadgroup float scratch[32];
	float ss = 0.0f;
	for (uint i = tid; i < d; i += tg_size) {
		const float f = precise::tanh(fo[i]);
		const float a = precise::tanh(ga[i]);
		const float v = c[i] - f * c[i] + a * m[i];
		o[i] = v;
		ss = fma(v, v, ss);
	}
	const float tot = ink2_tg_sum(ss, scratch, sg, lane, n_sg);
	const float inv = 1.0f / precise::sqrt(tot / float(d) + p.eps);
	for (uint i = tid; i < d; i += tg_size)
		o[i] = o[i] * inv * norm_w[i];
}

/* -------------------------------------------------------------------------- */
/* ink2_conv                                                                  */
/*   One thread per channel, sequential over the chunk. The window is the     */
/*   channel's K - 1 history inputs (oldest first) followed by the chunk       */
/*   inputs; out = (x + sum_k w[k] win[t + k] + sum_lag dyn[lag] x[t - lag])   */
/*   * norm, in place. The history is replaced by the last K - 1 inputs.       */
/* -------------------------------------------------------------------------- */

kernel void ink2_conv(device float       *x    [[buffer(0)]],
		      device const float *w    [[buffer(1)]],
		      device float       *hist [[buffer(2)]],
		      device const float *dyn  [[buffer(3)]],
		      constant Ink2ConvParams &p [[buffer(4)]],
		      uint c                   [[thread_position_in_grid]])
{
	if (c >= p.C)
		return;
	const uint K = p.K;
	const uint P = K - 1u;
	float win[INK2_MAX_CONV];
	for (uint i = 0u; i < INK2_MAX_CONV; i++)
		win[i] = 0.0f;
	device float *hc = hist + ulong(c) * ulong(P);
	for (uint i = 0u; i < P; i++)
		win[i] = hc[i];
	device const float *wc = w + ulong(c) * ulong(K);
	const uint group = (p.dyn_heads != 0u) ? p.C / p.dyn_heads : 1u;

	for (uint t = 0u; t < p.n; t++) {
		device float *xp = x + ulong(t) * ulong(p.x_stride) + ulong(c);
		const float cur = *xp;
		win[P] = cur;
		float acc = 0.0f;
		for (uint k = 0u; k < K; k++)
			acc = fma(wc[k], win[k], acc);
		if (p.dyn_heads != 0u) {
			device const float *taps = dyn + ulong(t) * ulong(p.dyn_stride) + ulong(c / group) * ulong(K);
			for (uint lag = 0u; lag < K; lag++)
				acc = fma(taps[lag], win[P - lag], acc);
		}
		*xp = (cur + acc) * p.norm;
		for (uint i = 0u; i < P; i++)
			win[i] = win[i + 1u];
	}
	for (uint i = 0u; i < P; i++)
		hc[i] = win[i];
}

/* -------------------------------------------------------------------------- */
/* Paged KV addressing and row stores                                         */
/*   Position p of a slot lives in physical block                             */
/*     ring_blocks != 0 ? ring_base + (p >> 4) % ring_blocks : table[p >> 4]  */
/*   of the visit's [block][Hkv][16 rows][row_bytes] array (kv_pool_row_offset);*/
/*   `table` is the slot's block-table row (full-attention visits only).      */
/*   A sliding visit keeps a private ring, so the row of position p is        */
/*   overwritten by position p + 16 * ring_blocks, which its window never     */
/*   reaches.                                                                 */
/* -------------------------------------------------------------------------- */

inline uint ink2_phys_block(device const uint *table, uint ring_blocks, uint ring_base, uint pos)
{
	const uint lb = pos >> 4;
	return (ring_blocks != 0u) ? ring_base + (lb % ring_blocks) : table[lb];
}

/*
 * Rounds x[0, hd) * f into one cache row (F16, Q8_0 or Q4_0). x is the head's FP32 staging row, which a
 * quantized store scales in place so the shared group codec (kv_pack_group32) packs exactly the values
 * the CPU reference quantizes.
 */
inline void ink2_store_kv_row(uint kv_type, device float *x, float f, device uchar *dst, uint hd, uint lane)
{
	if (!kv_type_uses_group32(kv_type)) {
		if (kv_type == KV_TYPE_F16) {
			device half *h = (device half *)dst;
			for (uint i = lane; i < hd; i += 32u)
				h[i] = half(x[i] * f);
		} else if (kv_type == KV_TYPE_BF16) {
			device ushort *b = (device ushort *)dst;
			for (uint i = lane; i < hd; i += 32u)
				b[i] = f32_to_bf16_bits(x[i] * f);
		} else {
			for (uint i = lane; i < hd; i += 32u)
				dst[i] = kv_f32_to_fp8_e4m3fn(x[i] * f);
		}
		return;
	}
	for (uint i = lane; i < hd; i += 32u)
		x[i] = x[i] * f;
	simdgroup_barrier(mem_flags::mem_device);
	const uint ng = hd >> 5;
	if (lane < ng)
		kv_pack_group32(kv_type, x + ulong(lane) * 32ul, dst + ulong(lane) * ulong(kv_group_bytes(kv_type)));
}

/* -------------------------------------------------------------------------- */
/* ink2_qkrv_prep                                                             */
/*   Grid: (n) threadgroups, 128 threads; a simdgroup handles one head vector. */
/*   Q / relative: x *= scale; x *= thr / max(|x|, thr); x *= tau (full layers)*/
/*   K: x *= thr / max(|x|, thr);  V: x *= 1 / rms(x);  K / V stored in the    */
/*   cache row format: token t, head h at kc + (t * Hkv + h) * row_bytes.      */
/* -------------------------------------------------------------------------- */

inline void ink2_l2_clip(device float *x, device const float *scale, uint len, float thr, float tau, uint lane)
{
	float ss = 0.0f;
	for (uint i = lane; i < len; i += 32u) {
		const float v = x[i] * scale[i];
		x[i] = v;
		ss = fma(v, v, ss);
	}
	ss = simd_sum(ss);
	const float f = thr / max(precise::sqrt(ss), thr);
	for (uint i = lane; i < len; i += 32u)
		x[i] = x[i] * f * tau;
}

/* dst_k / dst_v address head 0 of the token's row; head h is h * (k|v)_head_stride bytes further. */
inline void ink2_qkrv_prep_token(device float       *q,
				 device const float *q_clip,
				 device float       *rel,
				 device const float *rel_clip,
				 device float       *k,
				 device float       *v,
				 device uchar       *dst_k,
				 uint                k_head_stride,
				 uint                kv_type_k,
				 device uchar       *dst_v,
				 uint                v_head_stride,
				 uint                kv_type_v,
				 uint                abs_pos,
				 uint                H,
				 uint                Hkv,
				 uint                hd,
				 uint                R,
				 uint                log_floor,
				 uint                use_tau,
				 float               alpha,
				 float               qk_clip,
				 float               rel_clip_thr,
				 float               rms_eps,
				 uint                sg,
				 uint                lane,
				 uint                n_sg)
{
	float tau = 1.0f;
	if (use_tau != 0u)
		tau = 1.0f + alpha * precise::log(max(1.0f, float(abs_pos + 1u) / float(log_floor)));

	const uint total = 2u * H + 2u * Hkv;
	for (uint vec = sg; vec < total; vec += n_sg) {
		if (vec < H) {
			ink2_l2_clip(q + ulong(vec) * hd, q_clip + ulong(vec) * hd, hd, qk_clip, tau, lane);
		} else if (vec < 2u * H) {
			const uint h = vec - H;
			ink2_l2_clip(rel + ulong(h) * R, rel_clip + ulong(h) * R, R, rel_clip_thr, tau, lane);
		} else if (vec < 2u * H + Hkv) {
			const uint h = vec - 2u * H;
			device float *x = k + ulong(h) * hd;
			float ss = 0.0f;
			for (uint i = lane; i < hd; i += 32u)
				ss = fma(x[i], x[i], ss);
			ss = simd_sum(ss);
			const float f = qk_clip / max(precise::sqrt(ss), qk_clip);
			ink2_store_kv_row(kv_type_k, x, f, dst_k + ulong(h) * ulong(k_head_stride), hd, lane);
		} else {
			const uint h = vec - 2u * H - Hkv;
			device float *x = v + ulong(h) * hd;
			float ss = 0.0f;
			for (uint i = lane; i < hd; i += 32u)
				ss = fma(x[i], x[i], ss);
			ss = simd_sum(ss);
			const float s = 1.0f / precise::sqrt(ss / float(hd) + rms_eps);
			ink2_store_kv_row(kv_type_v, x, s, dst_v + ulong(h) * ulong(v_head_stride), hd, lane);
		}
	}
}

kernel void ink2_qkrv_prep(device float       *q      [[buffer(0)]],
			   device const float *q_clip [[buffer(1)]],
			   device float       *rel    [[buffer(2)]],
			   device const float *rel_clip [[buffer(3)]],
			   device float       *k      [[buffer(4)]],
			   device float       *v      [[buffer(5)]],
			   device uchar       *kc     [[buffer(6)]],
			   device uchar       *vc     [[buffer(7)]],
			   constant Ink2PrepParams &p [[buffer(8)]],
			   uint t                     [[threadgroup_position_in_grid]],
			   uint sg                    [[simdgroup_index_in_threadgroup]],
			   uint lane                  [[thread_index_in_simdgroup]],
			   uint n_sg                  [[simdgroups_per_threadgroup]])
{
	if (t >= p.n)
		return;
	const uint H = p.H, Hkv = p.Hkv, hd = p.hd, R = p.R;
	const ulong kvd = ulong(Hkv) * ulong(hd);
	ink2_qkrv_prep_token(q + ulong(t) * ulong(H) * ulong(hd), q_clip,
			     rel + ulong(t) * ulong(H) * ulong(R), rel_clip,
			     k + ulong(t) * kvd, v + ulong(t) * kvd,
			     kc + ulong(t) * ulong(Hkv) * ulong(p.k_row_bytes), p.k_row_bytes, p.kv_type_k,
			     vc + ulong(t) * ulong(Hkv) * ulong(p.v_row_bytes), p.v_row_bytes, p.kv_type_v,
			     p.pos + t, H, Hkv, hd, R, p.log_floor, p.use_tau,
			     p.alpha, p.qk_clip, p.rel_clip, p.rms_eps, sg, lane, n_sg);
}

/*
 * ink2_qkrv_kv_commit: single-token decode (n == 1) fused Q/K/R/V prep + KV commit.
 * Writes the prepared K / V rows straight into the visit's paged cache at position p.pos, eliminating
 * both the staged chunk rows and the subsequent ink2_kv_commit launch; ink2_attention then reads the
 * token's own key back from the cache (cache_end = pos + 1).
 */
kernel void ink2_qkrv_kv_commit(device float                  *q        [[buffer(0)]],
				device const float            *q_clip   [[buffer(1)]],
				device float                  *rel      [[buffer(2)]],
				device const float            *rel_clip [[buffer(3)]],
				device float                  *k        [[buffer(4)]],
				device float                  *v        [[buffer(5)]],
				device uchar                  *kcache   [[buffer(6)]],
				device uchar                  *vcache   [[buffer(7)]],
				constant Ink2PrepCommitParams &p        [[buffer(8)]],
				device const uint             *table    [[buffer(9)]],
				uint sg                                 [[simdgroup_index_in_threadgroup]],
				uint lane                               [[thread_index_in_simdgroup]],
				uint n_sg                               [[simdgroups_per_threadgroup]])
{
	const uint phys = ink2_phys_block(table, p.ring_blocks, p.ring_base, p.pos);
	const uint off  = p.pos & (KV_BLOCK_SIZE - 1u);
	ink2_qkrv_prep_token(q, q_clip, rel, rel_clip, k, v,
			     kcache + kv_pool_row_offset(phys, 0u, off, p.Hkv, p.k_row_bytes),
			     KV_BLOCK_SIZE * p.k_row_bytes, p.kv_type_k,
			     vcache + kv_pool_row_offset(phys, 0u, off, p.Hkv, p.v_row_bytes),
			     KV_BLOCK_SIZE * p.v_row_bytes, p.kv_type_v,
			     p.pos, p.H, p.Hkv, p.hd, p.R, p.log_floor, p.use_tau,
			     p.alpha, p.qk_clip, p.rel_clip, p.rms_eps, sg, lane, n_sg);
}

/* -------------------------------------------------------------------------- */
/* ink2_attention                                                             */
/*   Grid: ceil(n * H / (8 / split)) threadgroups, 256 threads (8 simdgroups).  */
/*   One (token, head) pair is served by `split` (1, 2, 4 or 8) simdgroups that */
/*   take interleaved blocks of 32 keys; the partial online-softmax states are  */
/*   merged through threadgroup memory. Keys j in [max(0, p - window + 1), p]   */
/*   (p = pos + t): j >= cache_end come from the chunk's staged rows kc / vc    */
/*   (row j - pos), j < cache_end from the paged visit cache (kcache / vcache,  */
/*   addressed through ink2_phys_block); both hold F16 / Q8_0 / Q4_0 rows that  */
/*   are dequantized on read. A chunk keeps cache_end = pos; the fused decode   */
/*   commit has already written the token itself, so decode uses pos + 1.       */
/*   Per block lane = key for the logits (q . k * scale + bias[dist] . rel while*/
/*   dist < rel_extent) and lane owns four consecutive head dims per 128 for    */
/*   the value sum. The softmax starts at the sink logit, which carries no      */
/*   value, and is seeded by part 0 only. The output is multiplied by           */
/*   sigmoid(gate).                                                             */
/* -------------------------------------------------------------------------- */

inline device const uchar *ink2_kv_row(device const uchar *staged,
				       device const uchar *cache,
				       device const uint  *table,
				       constant Ink2AttnParams &p,
				       uint                j,
				       uint                g,
				       uint                row_bytes)
{
	if (j >= p.cache_end)
		return staged + (ulong(j - p.pos) * ulong(p.Hkv) + ulong(g)) * ulong(row_bytes);
	const uint phys = ink2_phys_block(table, p.ring_blocks, p.ring_base, j);
	return cache + kv_pool_row_offset(phys, g, j & (KV_BLOCK_SIZE - 1u), p.Hkv, row_bytes);
}

kernel void ink2_attention(device const float *q        [[buffer(0)]],
			   device const float *rel      [[buffer(1)]],
			   device const float *sink     [[buffer(2)]],
			   device const float *gate     [[buffer(3)]],
			   device const uchar *kc       [[buffer(4)]],
			   device const uchar *vc       [[buffer(5)]],
			   device const uchar *kcache   [[buffer(6)]],
			   device const uchar *vcache   [[buffer(7)]],
			   device const float *rel_bias [[buffer(8)]],
			   device float       *att      [[buffer(9)]],
			   constant Ink2AttnParams &p   [[buffer(10)]],
			   device const uint  *table    [[buffer(11)]],
			   uint tgid                    [[threadgroup_position_in_grid]],
			   uint sg                      [[simdgroup_index_in_threadgroup]],
			   uint lane                    [[thread_index_in_simdgroup]])
{
	/* qs[sg] also carries the partial value sums of simdgroup sg during the merge. */
	threadgroup float qs[INK2_ATT_SG][INK2_ATT_MAX_HD];
	threadgroup float rs[INK2_ATT_SG][INK2_ATT_MAX_REL];
	threadgroup float ms[INK2_ATT_SG];
	threadgroup float ls[INK2_ATT_SG];

	const uint split     = p.split;
	const uint pair_slot = sg / split;
	const uint part      = sg % split;
	const uint gpair     = tgid * (INK2_ATT_SG / split) + pair_slot;
	const bool active    = gpair < p.n * p.H;

	const uint hd  = p.hd;
	const uint R   = p.R;
	uint t = 0u, h = 0u;
	float m = -INK2_NEG_BIG;
	float l = 0.0f;
	float4 acc[INK2_ATT_MAX_VPL];
	for (uint c = 0u; c < INK2_ATT_MAX_VPL; c++)
		acc[c] = float4(0.0f);

	if (active) {
		t = gpair / p.H;
		h = gpair % p.H;
		const uint g  = h / (p.H / p.Hkv);
		const uint pa = p.pos + t;
		const uint j0 = (p.window > 0u && pa + 1u > p.window) ? pa + 1u - p.window : 0u;

		if (kv_type_is_rotated(p.kv_type_k)) {
			const uint ng = hd >> 5;
			for (uint grp = 0u; grp < ng; grp++) {
				const uint i = (grp << 5) + lane;
				qs[sg][i] = kv_rht32_forward_wave(q[(ulong(t) * p.H + h) * hd + i], lane);
			}
		} else {
			for (uint i = lane; i < hd; i += 32u)
				qs[sg][i] = q[(ulong(t) * p.H + h) * hd + i];
		}
		for (uint r = lane; r < R; r += 32u)
			rs[sg][r] = rel[(ulong(t) * p.H + h) * R + r];
		simdgroup_barrier(mem_flags::mem_threadgroup);

		if (part == 0u) {
			m = sink[ulong(t) * p.H + h];
			l = 1.0f;
		}
		const bool rel_vec = (R & 3u) == 0u;

		for (uint kb = j0 + 32u * part; kb <= pa; kb += 32u * split) {
			const uint j = kb + lane;
			const bool valid = j <= pa;
			float s = -INFINITY;
			if (valid) {
				device const uchar *krow = ink2_kv_row(kc, kcache, table, p, j, g, p.k_row_bytes);
				float dotp = 0.0f;
				for (uint i = 0u; i < hd; i += 4u) {
					const float4 k4 = kv_load4(p.kv_type_k, krow, i);
					const float4 q4 = *(threadgroup const float4 *)&qs[sg][i];
					dotp = fma(q4.x, k4.x, dotp);
					dotp = fma(q4.y, k4.y, dotp);
					dotp = fma(q4.z, k4.z, dotp);
					dotp = fma(q4.w, k4.w, dotp);
				}
				s = dotp * p.scale;
				const uint dist = pa - j;
				if (dist < p.rel_extent) {
					device const float *brow = rel_bias + ulong(dist) * R;
					float rb = 0.0f;
					if (rel_vec) {
						for (uint r = 0u; r < R; r += 4u) {
							const float4 b4 = *(device const float4 *)(brow + r);
							const float4 r4 = *(threadgroup const float4 *)&rs[sg][r];
							rb = fma(b4.x, r4.x, rb);
							rb = fma(b4.y, r4.y, rb);
							rb = fma(b4.z, r4.z, rb);
							rb = fma(b4.w, r4.w, rb);
						}
					} else {
						for (uint r = 0u; r < R; r++)
							rb = fma(brow[r], rs[sg][r], rb);
					}
					s += rb;
				}
			}
			const float bmax  = simd_max(s);
			const float m_new = max(m, bmax);
			const float corr  = precise::exp(m - m_new);
			const float pj    = valid ? precise::exp(s - m_new) : 0.0f;
			l = l * corr + simd_sum(pj);
			for (uint c = 0u; c < INK2_ATT_MAX_VPL; c++)
				acc[c] *= corr;
			const uint nk = min(32u, pa + 1u - kb);
			for (uint kk = 0u; kk < nk; kk++) {
				const float pk = simd_shuffle(pj, kk);
				device const uchar *vrow = ink2_kv_row(vc, vcache, table, p, kb + kk, g, p.v_row_bytes);
				for (uint c = 0u; c < INK2_ATT_MAX_VPL; c++) {
					const uint di = 4u * (lane + 32u * c);
					if (di < hd)
						acc[c] = fma(float4(pk), kv_load4(p.kv_type_v, vrow, di), acc[c]);
				}
			}
			m = m_new;
		}
	}

	if (split > 1u) {
		/* Publish this part's softmax state; part 0 of each pair merges them. */
		if (active) {
			/* qs[sg] held q until the key loop ended; order those reads before the overwrite. */
			simdgroup_barrier(mem_flags::mem_threadgroup);
			if (lane == 0u) {
				ms[sg] = m;
				ls[sg] = l;
			}
			for (uint c = 0u; c < INK2_ATT_MAX_VPL; c++) {
				const uint di = 4u * (lane + 32u * c);
				if (di < hd)
					*(threadgroup float4 *)&qs[sg][di] = acc[c];
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (!active || part != 0u)
			return;
		const uint base = pair_slot * split;
		float big = ms[base];
		for (uint s2 = 1u; s2 < split; s2++)
			big = max(big, ms[base + s2]);
		l = 0.0f;
		for (uint c = 0u; c < INK2_ATT_MAX_VPL; c++)
			acc[c] = float4(0.0f);
		for (uint s2 = 0u; s2 < split; s2++) {
			const float w = precise::exp(ms[base + s2] - big);
			l = fma(ls[base + s2], w, l);
			for (uint c = 0u; c < INK2_ATT_MAX_VPL; c++) {
				const uint di = 4u * (lane + 32u * c);
				if (di < hd)
					acc[c] = fma(*(threadgroup const float4 *)&qs[base + s2][di], float4(w), acc[c]);
			}
		}
	} else if (!active) {
		return;
	}

	device float *o = att + (ulong(t) * p.H + h) * hd;
	device const float *gt = gate + (ulong(t) * p.H + h) * hd;
	if (kv_type_is_rotated(p.kv_type_v)) {
		simdgroup_barrier(mem_flags::mem_threadgroup);
		for (uint c = 0u; c < INK2_ATT_MAX_VPL; c++) {
			const uint di = 4u * (lane + 32u * c);
			if (di < hd)
				*(threadgroup float4 *)&qs[sg][di] = acc[c] / l;
		}
		simdgroup_barrier(mem_flags::mem_threadgroup);
		const uint ng = hd >> 5;
		for (uint grp = 0u; grp < ng; grp++) {
			const uint i = (grp << 5) + lane;
			const float val = kv_rht32_inverse_wave(qs[sg][i], lane);
			o[i] = val * (1.0f / (1.0f + precise::exp(-gt[i])));
		}
	} else {
		for (uint c = 0u; c < INK2_ATT_MAX_VPL; c++) {
			const uint di = 4u * (lane + 32u * c);
			if (di < hd) {
				const float4 g4 = *(device const float4 *)(gt + di);
				*(device float4 *)(o + di) = (acc[c] / l) * (1.0f / (1.0f + precise::exp(-g4)));
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* ink2_kv_commit: copies the staged K / V rows of chunk tokens [t0, n) into   */
/* the visit's paged cache (position pos + t); a sliding visit commits only   */
/* the last 16 * ring_blocks tokens, so the newest writer wins a wrapping     */
/* ring. One thread moves one 16-bit word of one (token, head) row; rows are  */
/* 2-byte multiples in every format.                                          */
/* -------------------------------------------------------------------------- */

kernel void ink2_kv_commit(device const uchar *kc     [[buffer(0)]],
			   device const uchar *vc     [[buffer(1)]],
			   device uchar       *kcache [[buffer(2)]],
			   device uchar       *vcache [[buffer(3)]],
			   device const uint  *table  [[buffer(4)]],
			   constant Ink2CommitParams &p [[buffer(5)]],
			   uint gid                   [[thread_position_in_grid]])
{
	const uint k_words = p.k_row_bytes >> 1;
	const uint v_words = p.v_row_bytes >> 1;
	const uint words   = max(k_words, v_words);
	const uint per_tok = p.Hkv * words;
	if (gid >= p.n_write * per_tok)
		return;
	const uint tt  = p.t0 + gid / per_tok;
	const uint rem = gid % per_tok;
	const uint g   = rem / words;
	const uint w   = rem % words;
	const uint pos  = p.pos + tt;
	const uint phys = ink2_phys_block(table, p.ring_blocks, p.ring_base, pos);
	const uint off  = pos & (KV_BLOCK_SIZE - 1u);
	const ulong src = (ulong(tt) * ulong(p.Hkv) + ulong(g));
	if (w < k_words) {
		device const ushort *s = (device const ushort *)(kc + src * ulong(p.k_row_bytes));
		device ushort *d = (device ushort *)(kcache + kv_pool_row_offset(phys, g, off, p.Hkv, p.k_row_bytes));
		d[w] = s[w];
	}
	if (w < v_words) {
		device const ushort *s = (device const ushort *)(vc + src * ulong(p.v_row_bytes));
		device ushort *d = (device ushort *)(vcache + kv_pool_row_offset(phys, g, off, p.Hkv, p.v_row_bytes));
		d[w] = s[w];
	}
}

/* -------------------------------------------------------------------------- */
/* ink2_router                                                                */
/*   Grid: (ceil(n / 4)) threadgroups, 128 threads; one simdgroup per token.   */
/*   prob = sigmoid(logit); the top_k experts by prob + bias (ties -> lower     */
/*   index) get weight prob / (sum of selected probs + eps) * weights_scale     */
/*   * down_scale[expert].                                                      */
/* -------------------------------------------------------------------------- */

kernel void ink2_router(device const float *logits     [[buffer(0)]],
			device const float *bias       [[buffer(1)]],
			device const float *down_scale [[buffer(2)]],
			device int         *ids        [[buffer(3)]],
			device float       *weights    [[buffer(4)]],
			constant Ink2RouterParams &p   [[buffer(5)]],
			uint tgid                      [[threadgroup_position_in_grid]],
			uint sg                        [[simdgroup_index_in_threadgroup]],
			uint lane                      [[thread_index_in_simdgroup]],
			uint n_sg                      [[simdgroups_per_threadgroup]])
{
	const uint t = tgid * n_sg + sg;
	if (t >= p.n)
		return;
	const uint E = p.n_experts;
	device const float *lg = logits + ulong(t) * ulong(E);

	float pr[INK2_ROUTER_LANES];
	float sel[INK2_ROUTER_LANES];
	for (uint i = 0u; i < INK2_ROUTER_LANES; i++) {
		const uint e = lane + 32u * i;
		if (e < E) {
			const float pv = ink2_sigmoid(lg[e]);
			pr[i]  = pv;
			sel[i] = pv + bias[e];
		} else {
			pr[i]  = 0.0f;
			sel[i] = -INFINITY;
		}
	}

	uint  my_id = 0u;
	float my_p  = 0.0f;
	float wsum  = 0.0f;
	for (uint k = 0u; k < p.top_k; k++) {
		float bv = -INFINITY;
		uint  bi = 0xFFFFFFFFu;
		for (uint i = 0u; i < INK2_ROUTER_LANES; i++) {
			if (sel[i] > bv) {
				bv = sel[i];
				bi = lane + 32u * i;
			}
		}
		const float gv = simd_max(bv);
		const uint gi = simd_min((bv == gv) ? bi : 0xFFFFFFFFu);
		float pv = 0.0f;
		if (lane == (gi & 31u)) {
			pv = pr[gi >> 5];
			sel[gi >> 5] = -INFINITY;
		}
		pv = simd_sum(pv);
		wsum += pv;
		if (lane == k) {
			my_id = gi;
			my_p  = pv;
		}
	}
	const float denom = (p.norm_weights != 0u) ? (wsum + p.norm_eps) : 1.0f;
	if (lane < p.top_k) {
		ids[ulong(t) * p.top_k + lane] = int(my_id);
		weights[ulong(t) * p.top_k + lane] = (my_p / denom * p.weights_scale) * down_scale[my_id];
	}
}

kernel void ink2_softcap(device float *x [[buffer(0)]],
			 constant Ink2SoftcapParams &p [[buffer(1)]],
			 uint gid         [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	x[gid] = precise::tanh(x[gid] / p.cap) * p.cap;
}

#endif /* CINDER_ENGINE_INKLING2_OPS_METAL */
