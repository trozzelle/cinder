/*
 * Cinder: engine/kernels/glm5_ops.metal
 *
 * GLM-5.3-Flash (ArchKind::Glm5Next) kernels for Metal 3.1 / 4: generalized mHC, Kimi Delta
 * Attention (KDA) and DeepSeek Sparse Attention (DSA). Every kernel is the FP32 twin of its
 * engine/glm5_model.{h,cpp} reference; every matrix multiplication of the model (projections,
 * router, experts, lm_head) runs through the format-owning quant registry, so nothing here
 * knows how a checkpoint stores its weights.
 *
 *   glm5_mhc_pre            RMS-normalized flat-stream projection fn . x, pre / post gates, Sinkhorn-Knopp
 *                           residual mix, stream collapse and the layer's RMSNorm -> branch input + inject record
 *   glm5_mhc_post           x_new[s] = post[s] * branch + sum_j comb[j][s] * x_old[j]   (in place)
 *
 *   kda_gate_prep           g_log = lower_bound * sigmoid(exp(a_log) * (f_raw + dt_bias)), beta = sigmoid(b_raw)
 *   kda_conv_silu(_batched) causal depthwise convolution + SiLU of the q | k | v streams with a carried history
 *   kda_l2norm_qk           per-head L2 normalization of q (scaled) and k
 *   kda_decode_step         the delta-rule recurrence, token by token (decode, small calls, history recording)
 *   kda_chunk_wy_prep       per (chunk, head): cumulative decay, intra-chunk WY factors W / U, Aq, q~ and k^
 *   kda_chunk_wy_state_out  per (head, value row): chunk outputs and the carried state across chunks
 *   kda_output_gate         rmsnorm(y; o_norm) * sigmoid(g_raw) per head
 *
 *   dsa_idx_prep            LayerNorm + RoPE of the indexer key; [key | pool gate] row into the indexer cache
 *   dsa_pool_blocks         per completed block of kpool keys: softmax(gate + ape)-weighted pooling
 *   dsa_select_blocks       block scores sum_h w[h] relu(q[h] . pool[b]); top (index_topk / kpool) blocks, ascending
 *   mla_decode_sparse_splitk_p1
 *                           absorbed MLA attention over the selected blocks plus the tail; its partials merge with
 *                           the dense mla_decode_splitk_p2 (identical partial layout)
 *
 * KDA state layout (identical to CpuRefBackend, so snapshots and layer-state transfers are portable):
 *   conv    [3 * width][conv_k - 1]            q | k | v channels, the previous raw inputs oldest first
 *   delta_s [num_heads][head_dim (value)][head_dim (key)]
 * The chunk size is the simdgroup width: in kda_chunk_wy_state_out lane t of a simdgroup owns token t of
 * the chunk. Register tiles bound the geometry: KDA head_dim <= 256, DSA index head_dim <= 512,
 * hc_mult <= 16.
 *
 * Must be #included by metal_ops.metal after mla_ops.metal: it reuses MLA_NSG / MLA_LANE_*, mla_row_src,
 * kv_load_elem and the metal_common activations, and redefines none of them (ADR 0002 Invariant 6).
 * Everything new is prefixed glm5_ / kda_ / dsa_ / Glm5 / KDA_ / DSA_.
 */
#ifndef CINDER_ENGINE_GLM5_OPS_METAL
#define CINDER_ENGINE_GLM5_OPS_METAL

constant uint GLM5_MAX_HC       = 16u;
constant uint GLM5_MAX_MIX_ROWS = (2u + GLM5_MAX_HC) * GLM5_MAX_HC;
constant uint KDA_CHUNK         = 32u;  /* WY chunk: one token per simdgroup lane */
constant uint KDA_MAX_HEAD_DIM  = 256u; /* 8 row elements per lane */
constant uint KDA_ROWS_PER_TG   = 4u;   /* one value row per simdgroup */
constant uint DSA_MAX_HEAD_DIM  = 512u;

static_assert(KDA_CHUNK == 32u, "the KDA chunk is the simdgroup width");
static_assert(KDA_MAX_HEAD_DIM == 8u * 32u, "KDA register tiles hold 8 row elements per lane");

/* -------------------------------------------------------------------------- */
/* Threadgroup helpers                                                         */
/* -------------------------------------------------------------------------- */

/* Sum of one value per thread over the whole threadgroup, in a fixed order; every thread receives the result. */
inline float glm5_tg_sum(float v, threadgroup float *red, uint sg, uint lane, uint n_sg)
{
	v = simd_sum(v);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (lane == 0u)
		red[sg] = v;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float s = 0.0f;
	for (uint i = 0u; i < n_sg; i++)
		s += red[i];
	return s;
}

/* -------------------------------------------------------------------------- */
/* Generalized mHC                                                             */
/* -------------------------------------------------------------------------- */

/*
 * glm5_mhc_pre. Grid: (n_tokens, 1, 1) TGs, 256 threads.
 *   res     [n][hc * dim]          the stream state
 *   fn      [(2 + hc) * hc][hc * dim]   base [(2 + hc) * hc]   norm_w [dim]
 *   x_norm  [n][dim]               RMSNorm(sum_s pre[s] * x[s]; norm_w)
 *   inject  [n][hc + hc * hc]      post[hc] | comb[hc * hc] (row = source stream, column = destination)
 *   mix = (fn . x) * rsqrt(mean(x^2) + rms_eps)
 *   pre[s]  = sigmoid(mix[s] * scale_pre + base[s]) + eps
 *   post[s] = 2 * sigmoid(mix[hc + s] * scale_post + base[hc + s])
 *   comb    = sinkhorn(mix[2 hc + i hc + j] * scale_comb + base[2 hc + i hc + j])
 */
kernel void glm5_mhc_pre(device const float        *res    [[buffer(0)]],
			 device const float        *fn     [[buffer(1)]],
			 device const float        *base   [[buffer(2)]],
			 device const float        *norm_w [[buffer(3)]],
			 device float              *x_norm [[buffer(4)]],
			 device float              *inject [[buffer(5)]],
			 constant Glm5MhcPreParams &p      [[buffer(6)]],
			 uint t                            [[threadgroup_position_in_grid]],
			 uint tid                          [[thread_index_in_threadgroup]],
			 uint tg_size                      [[threads_per_threadgroup]],
			 uint sg                           [[simdgroup_index_in_threadgroup]],
			 uint lane                         [[thread_index_in_simdgroup]],
			 uint n_sg                         [[simdgroups_per_threadgroup]])
{
	if (t >= p.n_tokens || p.hc == 0u || p.hc > GLM5_MAX_HC)
		return;

	const uint  hc   = p.hc;
	const uint  D    = p.dim;
	const uint  F    = hc * D;
	const uint  rows = (2u + hc) * hc;
	const uint  W    = hc + hc * hc;
	device const float *xr = res + ulong(t) * ulong(F);

	threadgroup float red[32];
	threadgroup float mix[GLM5_MAX_MIX_ROWS];
	threadgroup float pre_g[GLM5_MAX_HC];
	threadgroup float comb[GLM5_MAX_HC * GLM5_MAX_HC];

	float ss = 0.0f;
	for (uint j = tid; j < F; j += tg_size) {
		const float v = xr[j];
		ss = fma(v, v, ss);
	}
	const float inv_rms = rsqrt(glm5_tg_sum(ss, red, sg, lane, n_sg) / float(F) + p.rms_eps);

	/* mix[m] = (fn[m] . x) * inv_rms; one simdgroup per row. */
	for (uint r = sg; r < rows; r += n_sg) {
		device const float *w = fn + ulong(r) * ulong(F);
		float acc = 0.0f;
		for (uint j = lane; j < F; j += 32u)
			acc = fma(w[j], xr[j], acc);
		acc = simd_sum(acc);
		if (lane == 0u)
			mix[r] = acc * inv_rms;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (tid < hc) {
		pre_g[tid] = sigmoid_f32(mix[tid] * p.scale_pre + base[tid]) + p.eps;
		inject[ulong(t) * ulong(W) + ulong(tid)] =
			2.0f * sigmoid_f32(mix[hc + tid] * p.scale_post + base[hc + tid]);
	}

	/* Sinkhorn-Knopp: row softmax + eps, column normalization, then iters - 1 row / column rounds. */
	if (tid < hc) {
		const uint i = tid;
		float mx = -INFINITY;
		for (uint j = 0u; j < hc; j++) {
			const float l = mix[2u * hc + i * hc + j] * p.scale_comb + base[2u * hc + i * hc + j];
			comb[i * hc + j] = l;
			mx = max(mx, l);
		}
		float z = 0.0f;
		for (uint j = 0u; j < hc; j++) {
			const float e = exp(comb[i * hc + j] - mx);
			comb[i * hc + j] = e;
			z += e;
		}
		for (uint j = 0u; j < hc; j++)
			comb[i * hc + j] = comb[i * hc + j] / z + p.eps;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (p.sinkhorn_iters > 0u) {
		for (uint it = 0u; it < p.sinkhorn_iters; it++) {
			if (it > 0u) {
				if (tid < hc) {
					float rs = 0.0f;
					for (uint j = 0u; j < hc; j++)
						rs += comb[tid * hc + j];
					for (uint j = 0u; j < hc; j++)
						comb[tid * hc + j] /= rs + p.eps;
				}
				threadgroup_barrier(mem_flags::mem_threadgroup);
			}
			if (tid < hc) {
				float cs = 0.0f;
				for (uint i = 0u; i < hc; i++)
					cs += comb[i * hc + tid];
				for (uint i = 0u; i < hc; i++)
					comb[i * hc + tid] /= cs + p.eps;
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	}
	for (uint i = tid; i < hc * hc; i += tg_size)
		inject[ulong(t) * ulong(W) + ulong(hc) + ulong(i)] = comb[i];

	/* Collapse the streams by the pre gates, then the layer's RMSNorm. */
	device float *o = x_norm + ulong(t) * ulong(D);
	float ss2 = 0.0f;
	for (uint d = tid; d < D; d += tg_size) {
		float acc = 0.0f;
		for (uint s = 0u; s < hc; s++)
			acc = fma(pre_g[s], xr[ulong(s) * ulong(D) + ulong(d)], acc);
		o[d] = acc;
		ss2 = fma(acc, acc, ss2);
	}
	const float inv2 = rsqrt(glm5_tg_sum(ss2, red, sg, lane, n_sg) / float(D) + p.rms_eps);
	for (uint d = tid; d < D; d += tg_size)
		o[d] = o[d] * inv2 * norm_w[d];
}

/*
 * glm5_mhc_post. Grid: 1D, n_tokens * dim threads. res[t][s] = post[s] * branch[t] + sum_j comb[j][s] * res[t][j].
 */
kernel void glm5_mhc_post(device float               *res    [[buffer(0)]],
			  device const float         *branch [[buffer(1)]],
			  device const float         *inject [[buffer(2)]],
			  constant Glm5MhcPostParams &p      [[buffer(3)]],
			  uint gid                           [[thread_position_in_grid]])
{
	const uint hc = p.hc;
	const uint D  = p.dim;
	if (hc == 0u || hc > GLM5_MAX_HC || gid >= p.n_tokens * D)
		return;
	const uint t = gid / D;
	const uint d = gid - t * D;
	const uint W = hc + hc * hc;

	device float *x = res + ulong(t) * ulong(hc) * ulong(D) + ulong(d);
	device const float *rec = inject + ulong(t) * ulong(W);
	float old[GLM5_MAX_HC];
	for (uint j = 0u; j < hc; j++)
		old[j] = x[ulong(j) * ulong(D)];
	const float b = branch[ulong(t) * ulong(D) + ulong(d)];
	for (uint s = 0u; s < hc; s++) {
		float acc = rec[s] * b;
		for (uint j = 0u; j < hc; j++)
			acc = fma(rec[hc + j * hc + s], old[j], acc);
		x[ulong(s) * ulong(D)] = acc;
	}
}

/* -------------------------------------------------------------------------- */
/* Kimi Delta Attention: gates, convolution, normalization                     */
/* -------------------------------------------------------------------------- */

/*
 * kda_gate_prep. Grid: 1D, n_tokens * (width + n_heads) threads.
 *   f_g  [n][width]   in: f_raw (the f_b output)   out: g_log
 *   b_beta [n][heads] in: b_raw                    out: beta
 */
kernel void kda_gate_prep(device float             *f_g     [[buffer(0)]],
			  device const float       *dt_bias [[buffer(1)]],
			  device const float       *a_log   [[buffer(2)]],
			  device float             *b_beta  [[buffer(3)]],
			  constant Glm5KdaGateParams &p     [[buffer(4)]],
			  uint gid                          [[thread_position_in_grid]])
{
	const uint W   = p.n_heads * p.head_dim;
	const uint n_g = p.n_tokens * W;
	if (gid < n_g) {
		const uint c = gid % W;
		const uint h = c / p.head_dim;
		f_g[gid] = p.lower_bound * sigmoid_f32(exp(a_log[h]) * (f_g[gid] + dt_bias[c]));
		return;
	}
	const uint i = gid - n_g;
	if (i < p.n_tokens * p.n_heads)
		b_beta[i] = sigmoid_f32(b_beta[i]);
}

/*
 * kda_conv_silu. Grid: 1D, 3 * width threads (one per channel; tokens run in order inside a thread).
 *   xq / xk / xv [n][width]   in: raw projection   out: silu(conv)   (in place: a channel only re-reads its
 *                                                  own history, which lives in `conv_state`)
 *   conv_w [3 * width][conv_k] (tap conv_k - 1 multiplies the current token)
 *   conv_state [3 * width][conv_k - 1], oldest first; hist_conv [slot][3 * width][conv_k - 1] receives the state
 *   after each token when record_history != 0.
 */
kernel void kda_conv_silu(device float                *xq         [[buffer(0)]],
			  device float                *xk         [[buffer(1)]],
			  device float                *xv         [[buffer(2)]],
			  device const float          *conv_w     [[buffer(3)]],
			  device float                *conv_state [[buffer(4)]],
			  device float                *hist_conv  [[buffer(5)]],
			  constant Glm5KdaConvParams  &p          [[buffer(6)]],
			  uint gid                                [[thread_position_in_grid]])
{
	const uint W = p.width;
	if (gid >= 3u * W)
		return;
	const uint s = gid / W;
	const uint c = gid - s * W;
	device float *x = (s == 0u) ? xq : ((s == 1u) ? xk : xv);

	const uint K    = p.conv_k;
	const uint hist = (K > 1u) ? (K - 1u) : 0u;
	device const float *wc = conv_w + ulong(gid) * ulong(K);
	device float *cs = conv_state + ulong(gid) * ulong(hist);
	const ulong slot_stride = ulong(3u * W) * ulong(hist);

	for (uint t = 0u; t < p.n_tokens; t++) {
		const ulong idx = ulong(t) * ulong(W) + ulong(c);
		const float x_cur = x[idx];
		float acc = 0.0f;
		for (uint m = 0u; m < hist; m++)
			acc = fma(cs[m], wc[m], acc);
		acc = fma(x_cur, wc[hist], acc);
		for (uint m = 0u; m + 1u < hist; m++)
			cs[m] = cs[m + 1u];
		if (hist > 0u)
			cs[hist - 1u] = x_cur;
		x[idx] = silu_f32(acc);
		if (p.record_history != 0u && hist > 0u) {
			const uint slot = p.hist_slot_offset + t;
			if (slot < p.max_hist_slots) {
				device float *hs = hist_conv + ulong(slot) * slot_stride + ulong(gid) * ulong(hist);
				for (uint m = 0u; m < hist; m++)
					hs[m] = cs[m];
			}
		}
	}
}

/*
 * kda_conv_silu_batched. Grid: (3 * width, n_items) threads: item t advances the state of slot_ids[t] by its single
 * token x[t].
 */
kernel void kda_conv_silu_batched(device float               *xq         [[buffer(0)]],
				  device float               *xk         [[buffer(1)]],
				  device float               *xv         [[buffer(2)]],
				  device const float         *conv_w     [[buffer(3)]],
				  device float               *conv_state [[buffer(4)]],
				  constant uint              *slot_ids   [[buffer(5)]],
				  constant Glm5KdaConvParams &p          [[buffer(6)]],
				  uint2 gid                              [[thread_position_in_grid]])
{
	const uint W = p.width;
	const uint t = gid.y;
	if (gid.x >= 3u * W || t >= p.n_tokens)
		return;
	const uint s = gid.x / W;
	const uint c = gid.x - s * W;
	device float *x = (s == 0u) ? xq : ((s == 1u) ? xk : xv);

	const uint K    = p.conv_k;
	const uint hist = (K > 1u) ? (K - 1u) : 0u;
	device const float *wc = conv_w + ulong(gid.x) * ulong(K);
	device float *cs = conv_state + ulong(slot_ids[t]) * ulong(3u * W) * ulong(hist) + ulong(gid.x) * ulong(hist);

	const ulong idx = ulong(t) * ulong(W) + ulong(c);
	const float x_cur = x[idx];
	float acc = 0.0f;
	for (uint m = 0u; m < hist; m++)
		acc = fma(cs[m], wc[m], acc);
	acc = fma(x_cur, wc[hist], acc);
	for (uint m = 0u; m + 1u < hist; m++)
		cs[m] = cs[m + 1u];
	if (hist > 0u)
		cs[hist - 1u] = x_cur;
	x[idx] = silu_f32(acc);
}

/*
 * kda_l2norm_qk. Grid: (n_heads, n_tokens) TGs, 128 threads.
 *   q[h] *= rsqrt(sum q[h]^2 + eps) * q_scale;  k[h] *= rsqrt(sum k[h]^2 + eps)
 */
kernel void kda_l2norm_qk(device float                *q    [[buffer(0)]],
			  device float                *k    [[buffer(1)]],
			  constant Glm5KdaNormParams  &p    [[buffer(2)]],
			  uint2 tgid                        [[threadgroup_position_in_grid]],
			  uint tid                          [[thread_index_in_threadgroup]],
			  uint2 tg_dim                      [[threads_per_threadgroup]],
			  uint sg                           [[simdgroup_index_in_threadgroup]],
			  uint lane                         [[thread_index_in_simdgroup]],
			  uint n_sg                         [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_tokens)
		return;
	const uint  tg_size = tg_dim.x * tg_dim.y;
	const ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);

	threadgroup float red[32];
	float qq = 0.0f;
	float kk = 0.0f;
	for (uint d = tid; d < p.head_dim; d += tg_size) {
		const float qv = q[base + d];
		const float kv = k[base + d];
		qq = fma(qv, qv, qq);
		kk = fma(kv, kv, kk);
	}
	const float q_inv = rsqrt(glm5_tg_sum(qq, red, sg, lane, n_sg) + p.eps) * p.q_scale;
	const float k_inv = rsqrt(glm5_tg_sum(kk, red, sg, lane, n_sg) + p.eps);
	for (uint d = tid; d < p.head_dim; d += tg_size) {
		q[base + d] *= q_inv;
		k[base + d] *= k_inv;
	}
}

/*
 * kda_output_gate. Grid: (n_heads, n_tokens) TGs, 128 threads.
 *   y[h] = y[h] * rsqrt(mean(y[h]^2) + eps) * o_norm * sigmoid(g_raw[h])  (in place)
 */
kernel void kda_output_gate(device float                  *y      [[buffer(0)]],
			    device const float            *g_raw  [[buffer(1)]],
			    device const float            *norm_w [[buffer(2)]],
			    constant Glm5KdaOutGateParams &p      [[buffer(3)]],
			    uint2 tgid                            [[threadgroup_position_in_grid]],
			    uint tid                              [[thread_index_in_threadgroup]],
			    uint2 tg_dim                          [[threads_per_threadgroup]],
			    uint sg                               [[simdgroup_index_in_threadgroup]],
			    uint lane                             [[thread_index_in_simdgroup]],
			    uint n_sg                             [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_tokens)
		return;
	const uint  tg_size = tg_dim.x * tg_dim.y;
	const ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);

	threadgroup float red[32];
	float ss = 0.0f;
	for (uint d = tid; d < p.head_dim; d += tg_size) {
		const float v = y[base + d];
		ss = fma(v, v, ss);
	}
	const float inv = rsqrt(glm5_tg_sum(ss, red, sg, lane, n_sg) / float(p.head_dim) + p.eps);
	for (uint d = tid; d < p.head_dim; d += tg_size)
		y[base + d] = y[base + d] * inv * norm_w[d] * sigmoid_f32(g_raw[base + d]);
}

/* -------------------------------------------------------------------------- */
/* Kimi Delta Attention: the recurrence                                        */
/* -------------------------------------------------------------------------- */

/*
 * One simdgroup owns one value row r of one head's state S[r][0, head_dim): its elements live in the lanes
 * (d = lane + 32 i, N per lane). Per token
 *     S[r][d] *= exp(g[d]);  kv = S[r] . k;  delta = (v[r] - kv) * beta;  S[r][d] += delta * k[d];  y[r] = S[r] . q
 * Rows are independent, so a simdgroup steps its row through all tokens of a call without synchronization and
 * reads / writes the state once.
 */
template <uint N>
inline void kda_step_row(device const float        *q,
			 device const float        *k,
			 device const float        *v,
			 device const float        *g_log,
			 device const float        *beta,
			 device uchar              *state,
			 ulong                      s_base,
			 device float              *y,
			 device uchar              *hist_s,
			 ulong                      hist_base,
			 constant Glm5KdaStepParams &p,
			 uint                       h,
			 uint                       r,
			 uint                       item,
			 ulong                      hist_slot_stride,
			 uint                       lane)
{
	const uint  hd = p.head_dim;
	const uint  H  = p.n_heads;
	const ulong W  = ulong(H) * ulong(hd);

	float s[N];
	#pragma unroll
	for (uint i = 0u; i < N; i++) {
		const uint d = lane + 32u * i;
		s[i] = (d < hd) ? state_load_f32(state, s_base + ulong(d), p.state_is_bf16) : 0.0f;
	}
	for (uint tt = 0u; tt < p.n_tokens; tt++) {
		const ulong t   = (p.is_batched != 0u) ? ulong(item) : ulong(tt);
		const ulong off = t * W + ulong(h) * ulong(hd);
		device const float *qh = q + off;
		device const float *kh = k + off;
		device const float *gh = g_log + off;

		float kd[N];
		float qd[N];
		float kv_part = 0.0f;
		#pragma unroll
		for (uint i = 0u; i < N; i++) {
			const uint d = lane + 32u * i;
			if (d < hd) {
				kd[i] = kh[d];
				qd[i] = qh[d];
				s[i]  = s[i] * exp(gh[d]);
				kv_part = fma(s[i], kd[i], kv_part);
			} else {
				kd[i] = 0.0f;
				qd[i] = 0.0f;
			}
		}
		const float kv    = simd_sum(kv_part);
		const float delta = (v[off + r] - kv) * beta[t * ulong(H) + ulong(h)];
		float y_part = 0.0f;
		#pragma unroll
		for (uint i = 0u; i < N; i++) {
			const uint d = lane + 32u * i;
			if (d < hd) {
				s[i]   = fma(delta, kd[i], s[i]);
				y_part = fma(s[i], qd[i], y_part);
			}
		}
		const float yv = simd_sum(y_part);
		if (lane == 0u)
			y[off + r] = yv;
		if (p.state_is_bf16 != 0u) {
			#pragma unroll
			for (uint i = 0u; i < N; i++)
				s[i] = bf16_bits_to_f32(f32_to_bf16_bits(s[i]));
		}

		if (p.record_history != 0u) {
			const uint slot = p.hist_slot_offset + tt;
			if (slot < p.max_hist_slots) {
				const ulong h_row = hist_base + ulong(slot) * hist_slot_stride;
				#pragma unroll
				for (uint i = 0u; i < N; i++) {
					const uint d = lane + 32u * i;
					if (d < hd)
						state_store_f32(hist_s, h_row + ulong(d), s[i], p.state_is_bf16);
				}
			}
		}
	}
	#pragma unroll
	for (uint i = 0u; i < N; i++) {
		const uint d = lane + 32u * i;
		if (d < hd)
			state_store_f32(state, s_base + ulong(d), s[i], p.state_is_bf16);
	}
}

/*
 * kda_decode_step. Grid: (ceil(head_dim / 4), n_heads, n_items) TGs, 128 threads (4 simdgroups = 4 value rows).
 *   q, k, v, g_log [n][width]   beta [n][heads]   y [n][width]
 *   state: the slot's [heads][head_dim][head_dim] (single slot) or the whole slot-major buffer (batched, slot_ids)
 *   hist_s: [slot][heads][head_dim][head_dim] ring receiving the state after each token (record_history)
 * Single slot: item 0 steps tokens 0 .. n_tokens - 1 of the call; batched: item i is token i of its own slot.
 */
kernel void kda_decode_step(device const float        *q         [[buffer(0)]],
			    device const float        *k         [[buffer(1)]],
			    device const float        *v         [[buffer(2)]],
			    device const float        *g_log     [[buffer(3)]],
			    device const float        *beta      [[buffer(4)]],
			    device uchar              *state     [[buffer(5)]],
			    device float              *y         [[buffer(6)]],
			    device uchar              *hist_s    [[buffer(7)]],
			    constant uint             *slot_ids  [[buffer(8)]],
			    constant Glm5KdaStepParams &p        [[buffer(9)]],
			    uint3 tgid                           [[threadgroup_position_in_grid]],
			    uint sg                              [[simdgroup_index_in_threadgroup]],
			    uint lane                            [[thread_index_in_simdgroup]])
{
	const uint hd = p.head_dim;
	const uint r  = tgid.x * KDA_ROWS_PER_TG + sg;
	const uint h  = tgid.y;
	const uint it = tgid.z;
	if (hd == 0u || hd > KDA_MAX_HEAD_DIM || r >= hd || h >= p.n_heads || it >= p.n_items)
		return;

	const ulong head_s = ulong(hd) * ulong(hd);
	const ulong slot_s = ulong(p.n_heads) * head_s;
	const ulong row    = ulong(h) * head_s + ulong(r) * ulong(hd);
	const ulong s_base = ((p.is_batched != 0u) ? ulong(slot_ids[it]) * slot_s : 0ul) + row;

	const uint dpl = (hd + 31u) >> 5;
	if (dpl <= 1u)
		kda_step_row<1>(q, k, v, g_log, beta, state, s_base, y, hist_s, row, p, h, r, it, slot_s, lane);
	else if (dpl <= 2u)
		kda_step_row<2>(q, k, v, g_log, beta, state, s_base, y, hist_s, row, p, h, r, it, slot_s, lane);
	else if (dpl <= 4u)
		kda_step_row<4>(q, k, v, g_log, beta, state, s_base, y, hist_s, row, p, h, r, it, slot_s, lane);
	else
		kda_step_row<8>(q, k, v, g_log, beta, state, s_base, y, hist_s, row, p, h, r, it, slot_s, lane);
}

/*
 * Chunked (C = 32) WY form. Per chunk, with G_t = sum_{s<=t} g_s (cumulative log-decay, per key channel):
 *   A[t][i]  = sum_d k_t k_i exp(G_t - G_i)  (i < t)         Aq[t][i] = sum_d q_t k_i exp(G_t - G_i)  (i <= t)
 *   W_t = beta_t (k_t e^{G_t} - sum_{i<t} A[t][i] W_i)       U_t = beta_t (v_t - sum_{i<t} A[t][i] U_i)
 *   Delta_t = U_t - S0 W_t                                    o_t = S0 (q_t e^{G_t}) + sum_{i<=t} Aq[t][i] Delta_i
 *   S_out   = S0 e^{G_C} + sum_i Delta_i (k_i e^{G_C - G_i})^T
 * kda_chunk_wy_prep produces everything independent of the carried state (parallel over chunk x head); the
 * state-dependent part runs in kda_chunk_wy_state_out, sequentially over chunks.
 */

/*
 * kda_chunk_wy_prep. Grid: (n_chunks, n_heads) TGs, 128 threads.
 *   inputs  q, k, v, g_log [n][width], beta [n][heads]
 *   gc      [n][width]            scratch: cumulative decay G within the chunk
 *   wm, um  [n][width]            W_t, U_t
 *   qt, kh  [n][width]            q_t e^{G_t},  k_t e^{G_C - G_t}
 *   aq      [n_chunks][heads][C][C]   Aq (lower triangle incl. the diagonal; the rest is not read)
 *   dend    [n_chunks][width]     e^{G_C}
 */
kernel void kda_chunk_wy_prep(device const float         *q     [[buffer(0)]],
			      device const float         *k     [[buffer(1)]],
			      device const float         *v     [[buffer(2)]],
			      device const float         *g_log [[buffer(3)]],
			      device const float         *beta  [[buffer(4)]],
			      device float               *gc    [[buffer(5)]],
			      device float               *wm    [[buffer(6)]],
			      device float               *um    [[buffer(7)]],
			      device float               *qt    [[buffer(8)]],
			      device float               *kh    [[buffer(9)]],
			      device float               *aq    [[buffer(10)]],
			      device float               *dend  [[buffer(11)]],
			      constant Glm5KdaChunkParams &p    [[buffer(12)]],
			      uint2 tgid                        [[threadgroup_position_in_grid]],
			      uint tid                          [[thread_index_in_threadgroup]],
			      uint sg                           [[simdgroup_index_in_threadgroup]],
			      uint lane                         [[thread_index_in_simdgroup]])
{
	const uint chunk = tgid.x;
	const uint h     = tgid.y;
	const uint hd    = p.head_dim;
	const uint H     = p.n_heads;
	if (chunk >= p.n_chunks || h >= H || hd == 0u || hd > KDA_MAX_HEAD_DIM)
		return;
	const ulong W  = ulong(H) * ulong(hd);
	const uint  t0 = chunk * KDA_CHUNK;
	const uint  Cn = min(KDA_CHUNK, p.n_tokens - t0);
	const ulong hoff = ulong(h) * ulong(hd);

	threadgroup float a_sh[KDA_CHUNK * KDA_CHUNK];

	/* 1. cumulative decay per key channel */
	for (uint d = tid; d < hd; d += 128u) {
		float G = 0.0f;
		for (uint t = 0u; t < Cn; t++) {
			G += g_log[ulong(t0 + t) * W + hoff + d];
			gc[ulong(t0 + t) * W + hoff + d] = G;
		}
		dend[ulong(chunk) * W + hoff + d] = exp(G);
	}
	threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

	/* 2. pairwise decayed products: one simdgroup per (t, i) pair, lanes over the key channels */
	const uint n_pairs = Cn * (Cn + 1u) / 2u;
	device float *aq_c = aq + (ulong(chunk) * ulong(H) + ulong(h)) * ulong(KDA_CHUNK * KDA_CHUNK);
	for (uint pr = sg; pr < n_pairs; pr += 4u) {
		uint t = uint((sqrt(8.0f * float(pr) + 1.0f) - 1.0f) * 0.5f);
		while (t * (t + 1u) / 2u > pr)
			t--;
		while ((t + 1u) * (t + 2u) / 2u <= pr)
			t++;
		const uint i = pr - t * (t + 1u) / 2u;
		device const float *gt = gc + ulong(t0 + t) * W + hoff;
		device const float *gi = gc + ulong(t0 + i) * W + hoff;
		device const float *kt = k + ulong(t0 + t) * W + hoff;
		device const float *ki = k + ulong(t0 + i) * W + hoff;
		device const float *qv = q + ulong(t0 + t) * W + hoff;
		float a = 0.0f;
		float b = 0.0f;
		for (uint d = lane; d < hd; d += 32u) {
			const float e = exp(gt[d] - gi[d]);
			const float kk = ki[d] * e;
			a = fma(kt[d], kk, a);
			b = fma(qv[d], kk, b);
		}
		a = simd_sum(a);
		b = simd_sum(b);
		if (lane == 0u) {
			if (i < t)
				a_sh[t * KDA_CHUNK + i] = a;
			aq_c[t * KDA_CHUNK + i] = b;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 3. forward substitution, one column (key channel d == value channel d) per thread */
	for (uint d = tid; d < hd; d += 128u) {
		device const float *gend = gc + ulong(t0 + Cn - 1u) * W + hoff;
		const float g_last = gend[d];
		for (uint t = 0u; t < Cn; t++) {
			const ulong row = ulong(t0 + t) * W + hoff + d;
			const float et  = exp(gc[row]);
			const float b   = beta[ulong(t0 + t) * ulong(H) + ulong(h)];
			float w = k[row] * et;
			float u = v[row];
			for (uint i = 0u; i < t; i++) {
				const float a = a_sh[t * KDA_CHUNK + i];
				const ulong ri = ulong(t0 + i) * W + hoff + d;
				w -= a * wm[ri];
				u -= a * um[ri];
			}
			wm[row] = b * w;
			um[row] = b * u;
			qt[row] = q[row] * et;
			kh[row] = k[row] * exp(g_last - gc[row]);
		}
	}
}

/*
 * kda_chunk_wy_state_out. Grid: (ceil(head_dim / 4), n_heads) TGs, 128 threads (one value row per simdgroup).
 * A simdgroup walks the chunks of its row in order; the row of S lives in registers (lane l: d = l + 32 i), and
 * lane t of the simdgroup holds token t's dot products / Delta_t[r] / o_t[r] (the chunk is 32 tokens wide).
 */
template <uint N>
inline void kda_chunk_row(device const float        *wm,
			  device const float        *um,
			  device const float        *qt,
			  device const float        *kh,
			  device const float        *aq,
			  device const float        *dend,
			  device uchar              *state,
			  ulong                      s_base,
			  device float              *y,
			  constant Glm5KdaChunkParams &p,
			  uint                       h,
			  uint                       r,
			  uint                       lane)
{
	const uint  hd = p.head_dim;
	const uint  H  = p.n_heads;
	const ulong W  = ulong(H) * ulong(hd);
	const ulong hoff = ulong(h) * ulong(hd);

	float s[N];
	#pragma unroll
	for (uint i = 0u; i < N; i++) {
		const uint d = lane + 32u * i;
		s[i] = (d < hd) ? state_load_f32(state, s_base + ulong(d), p.state_is_bf16) : 0.0f;
	}

	for (uint chunk = 0u; chunk < p.n_chunks; chunk++) {
		const uint t0 = chunk * KDA_CHUNK;
		const uint Cn = min(KDA_CHUNK, p.n_tokens - t0);

		/* S0 . W_t and S0 . (q_t e^{G_t}) for every token of the chunk; lane t keeps token t's pair */
		float my_dw = 0.0f;
		float my_dq = 0.0f;
		for (uint t = 0u; t < Cn; t++) {
			device const float *wr = wm + ulong(t0 + t) * W + hoff;
			device const float *qr = qt + ulong(t0 + t) * W + hoff;
			float accw = 0.0f;
			float accq = 0.0f;
			#pragma unroll
			for (uint i = 0u; i < N; i++) {
				const uint d = lane + 32u * i;
				if (d < hd) {
					accw = fma(s[i], wr[d], accw);
					accq = fma(s[i], qr[d], accq);
				}
			}
			const float dw = simd_sum(accw);
			const float dq = simd_sum(accq);
			if (lane == t) {
				my_dw = dw;
				my_dq = dq;
			}
		}

		/* Delta_t[r] = U_t[r] - S0[r] . W_t; o_t[r] = S0[r] . q~_t + sum_{i<=t} Aq[t][i] Delta_i[r] */
		const bool  live     = lane < Cn;
		const float my_delta = live ? (um[ulong(t0 + lane) * W + hoff + r] - my_dw) : 0.0f;
		float o = my_dq;
		device const float *arow = aq + ((ulong(chunk) * ulong(H) + ulong(h)) * ulong(KDA_CHUNK) + ulong(lane)) *
						ulong(KDA_CHUNK);
		for (uint i = 0u; i < Cn; i++) {
			const float di = simd_shuffle(my_delta, ushort(i));
			if (live && i <= lane)
				o = fma(arow[i], di, o);
		}
		if (live)
			y[ulong(t0 + lane) * W + hoff + r] = o;

		/* S_out[r][d] = S0[r][d] e^{G_C[d]} + sum_i Delta_i[r] k_i[d] e^{G_C[d] - G_i[d]} */
		#pragma unroll
		for (uint i = 0u; i < N; i++) {
			const uint d = lane + 32u * i;
			if (d < hd)
				s[i] *= dend[ulong(chunk) * W + hoff + d];
		}
		for (uint i = 0u; i < Cn; i++) {
			const float di = simd_shuffle(my_delta, ushort(i));
			device const float *kr = kh + ulong(t0 + i) * W + hoff;
			#pragma unroll
			for (uint j = 0u; j < N; j++) {
				const uint d = lane + 32u * j;
				if (d < hd)
					s[j] = fma(di, kr[d], s[j]);
			}
		}
	}

	#pragma unroll
	for (uint i = 0u; i < N; i++) {
		const uint d = lane + 32u * i;
		if (d < hd)
			state_store_f32(state, s_base + ulong(d), s[i], p.state_is_bf16);
	}
}

kernel void kda_chunk_wy_state_out(device const float         *wm    [[buffer(0)]],
				   device const float         *um    [[buffer(1)]],
				   device const float         *qt    [[buffer(2)]],
				   device const float         *kh    [[buffer(3)]],
				   device const float         *aq    [[buffer(4)]],
				   device const float         *dend  [[buffer(5)]],
				   device uchar               *state [[buffer(6)]],
				   device float               *y     [[buffer(7)]],
				   constant Glm5KdaChunkParams &p    [[buffer(8)]],
				   uint2 tgid                        [[threadgroup_position_in_grid]],
				   uint sg                           [[simdgroup_index_in_threadgroup]],
				   uint lane                         [[thread_index_in_simdgroup]])
{
	const uint hd = p.head_dim;
	const uint r  = tgid.x * KDA_ROWS_PER_TG + sg;
	const uint h  = tgid.y;
	if (hd == 0u || hd > KDA_MAX_HEAD_DIM || r >= hd || h >= p.n_heads)
		return;
	const ulong s_base = ulong(h) * ulong(hd) * ulong(hd) + ulong(r) * ulong(hd);

	const uint dpl = (hd + 31u) >> 5;
	if (dpl <= 1u)
		kda_chunk_row<1>(wm, um, qt, kh, aq, dend, state, s_base, y, p, h, r, lane);
	else if (dpl <= 2u)
		kda_chunk_row<2>(wm, um, qt, kh, aq, dend, state, s_base, y, p, h, r, lane);
	else if (dpl <= 4u)
		kda_chunk_row<4>(wm, um, qt, kh, aq, dend, state, s_base, y, p, h, r, lane);
	else
		kda_chunk_row<8>(wm, um, qt, kh, aq, dend, state, s_base, y, p, h, r, lane);
}

/* -------------------------------------------------------------------------- */
/* DeepSeek Sparse Attention                                                   */
/* -------------------------------------------------------------------------- */

/*
 * dsa_idx_prep. Grid: (n_tokens, 1, 1) TGs, 128 threads.
 *   k_in [n][hd] raw indexer key (x . wk)   g_in [n][hd] pool gate (x . gate; unused when has_gate == 0)
 *   key = LayerNorm(k_in; ln_w, ln_b), the leading rope_dim elements rotated for the token's position;
 *   idx[slot][pos] = [key | g_in]  (2 * hd floats per token; the gate half is zero when has_gate == 0)
 */
kernel void dsa_idx_prep(device const float      *k_in     [[buffer(0)]],
			 device const float      *g_in     [[buffer(1)]],
			 device const float      *ln_w     [[buffer(2)]],
			 device const float      *ln_b     [[buffer(3)]],
			 device const float      *inv_freq [[buffer(4)]],
			 device float            *idx      [[buffer(5)]],
			 constant uint           *slot_ids [[buffer(6)]],
			 constant uint           *positions [[buffer(7)]],
			 constant Glm5DsaIdxParams &p      [[buffer(8)]],
			 uint t                            [[threadgroup_position_in_grid]],
			 uint tid                          [[thread_index_in_threadgroup]],
			 uint tg_size                      [[threads_per_threadgroup]],
			 uint sg                           [[simdgroup_index_in_threadgroup]],
			 uint lane                         [[thread_index_in_simdgroup]],
			 uint n_sg                         [[simdgroups_per_threadgroup]])
{
	const uint hd = p.head_dim;
	if (t >= p.n_tokens || hd == 0u || hd > DSA_MAX_HEAD_DIM)
		return;

	threadgroup float k_sh[DSA_MAX_HEAD_DIM];
	threadgroup float red[32];
	device const float *kr = k_in + ulong(t) * ulong(hd);

	float sum = 0.0f;
	for (uint d = tid; d < hd; d += tg_size) {
		const float v = kr[d];
		k_sh[d] = v;
		sum += v;
	}
	const float mean = glm5_tg_sum(sum, red, sg, lane, n_sg) / float(hd);
	float sq = 0.0f;
	for (uint d = tid; d < hd; d += tg_size) {
		const float c = k_sh[d] - mean;
		sq = fma(c, c, sq);
	}
	const float inv = 1.0f / precise::sqrt(glm5_tg_sum(sq, red, sg, lane, n_sg) / float(hd) + p.eps);
	for (uint d = tid; d < hd; d += tg_size)
		k_sh[d] = (k_sh[d] - mean) * inv * ln_w[d] + ((p.has_bias != 0u) ? ln_b[d] : 0.0f);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint sid = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint pos = (p.is_batched != 0u) ? positions[t] : (p.pos_base + t);

	const uint half_r = p.rope_dim >> 1;
	for (uint i = tid; i < half_r; i += tg_size) {
		const float ang = float(pos) * inv_freq[i];
		const float c   = precise::cos(ang);
		const float s   = precise::sin(ang);
		const uint i0   = (p.rope_neox != 0u) ? i : (2u * i);
		const uint i1   = (p.rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);
		const float x0  = k_sh[i0];
		const float x1  = k_sh[i1];
		k_sh[i0] = x0 * c - x1 * s;
		k_sh[i1] = x0 * s + x1 * c;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	device float *dst = idx + ulong(sid) * ulong(p.slot_stride) + ulong(pos) * ulong(2u * hd);
	device const float *gr = g_in + ulong(t) * ulong(hd);
	for (uint d = tid; d < hd; d += tg_size) {
		dst[d]      = k_sh[d];
		dst[hd + d] = (p.has_gate != 0u) ? gr[d] : 0.0f;
	}
}

/*
 * dsa_pool_blocks. Grid: (max_blocks, n_items) TGs, 128 threads. Item i pools the blocks completed by the rows
 * [first, first + n_per_item) it wrote: [first / kpool, (first + n_per_item) / kpool). Per channel c:
 *   pool[b][c] = sum_j softmax_j(gate[j][c] + ape[j][c]) * key[j][c]   (j over the kpool rows of block b)
 *   kpool == 1: pool[b] = key (softmax over one element is 1), so ape is not read.
 */
kernel void dsa_pool_blocks(device const float      *idx      [[buffer(0)]],
			    device const float      *ape      [[buffer(1)]],
			    device float            *pool     [[buffer(2)]],
			    constant uint           *slot_ids [[buffer(3)]],
			    constant uint           *positions [[buffer(4)]],
			    constant Glm5DsaPoolParams &p     [[buffer(5)]],
			    uint2 tgid                        [[threadgroup_position_in_grid]],
			    uint tid                          [[thread_index_in_threadgroup]],
			    uint2 tg_dim                      [[threads_per_threadgroup]])
{
	const uint item = tgid.y;
	if (item >= p.n_items || p.kpool == 0u)
		return;
	const uint tg_size = tg_dim.x * tg_dim.y;
	const uint first = (p.is_batched != 0u) ? positions[item] : p.pos_base;
	const uint sid   = (p.is_batched != 0u) ? slot_ids[item] : p.slot_id;
	const uint b0    = first / p.kpool;
	const uint b1    = (first + p.n_per_item) / p.kpool;
	const uint b     = b0 + tgid.x;
	if (b >= b1)
		return;

	const uint hd = p.head_dim;
	device const float *rows = idx + ulong(sid) * ulong(p.idx_slot_stride) + ulong(b) * ulong(p.kpool) * ulong(2u * hd);
	device float *out = pool + ulong(sid) * ulong(p.pool_slot_stride) + ulong(b) * ulong(hd);
	for (uint c = tid; c < hd; c += tg_size) {
		if (p.kpool == 1u) {
			out[c] = rows[c];
			continue;
		}
		float mx = -INFINITY;
		for (uint j = 0u; j < p.kpool; j++)
			mx = max(mx, rows[ulong(j) * ulong(2u * hd) + ulong(hd) + ulong(c)] + ape[ulong(j) * ulong(hd) + ulong(c)]);
		float z   = 0.0f;
		float acc = 0.0f;
		for (uint j = 0u; j < p.kpool; j++) {
			const float e = exp(rows[ulong(j) * ulong(2u * hd) + ulong(hd) + ulong(c)] + ape[ulong(j) * ulong(hd) + ulong(c)] - mx);
			z += e;
			acc = fma(e, rows[ulong(j) * ulong(2u * hd) + ulong(c)], acc);
		}
		out[c] = acc / z;
	}
}

/*
 * dsa_select_blocks. Grid: (n_items, 1, 1) TGs, 256 threads.
 *   q_idx [n][n_heads][hd] (RoPE applied)   w_idx [n][n_heads] raw weights (times w_scale here)
 *   pool  the slots' pooled keys [slot][blocks][hd]
 *   Item t (absolute position pos, seq = pos + 1) pools np = seq / kpool complete blocks. np <= keep_blocks: the
 *   query attends every key and sel_counts[t] = GLM5_DSA_DENSE_SENTINEL. Otherwise the keep_blocks best blocks
 *   (score = sum_h w[h] relu(q[h] . pool[b]); equal scores prefer the lower block) are written to
 *   sel_blocks[t][0, keep_blocks) in ascending block order and sel_counts[t] = keep_blocks; the query then attends
 *   those blocks' tokens plus the tail tokens [np * kpool, seq).
 *   The k-th best score is found by a radix select over the order-preserving integer keys, so the selection is
 *   exact and deterministic.
 */
kernel void dsa_select_blocks(device const float           *q_idx     [[buffer(0)]],
			      device const float           *w_idx     [[buffer(1)]],
			      device const float           *pool      [[buffer(2)]],
			      device float                 *scores    [[buffer(3)]],
			      device uint                  *sel_blocks [[buffer(4)]],
			      device uint                  *sel_counts [[buffer(5)]],
			      constant uint                *slot_ids  [[buffer(6)]],
			      constant uint                *positions [[buffer(7)]],
			      constant Glm5DsaSelectParams &p         [[buffer(8)]],
			      uint item                              [[threadgroup_position_in_grid]],
			      uint tid                               [[thread_index_in_threadgroup]],
			      uint tg_size                           [[threads_per_threadgroup]],
			      uint sg                                [[simdgroup_index_in_threadgroup]],
			      uint lane                              [[thread_index_in_simdgroup]],
			      uint n_sg                              [[simdgroups_per_threadgroup]])
{
	if (item >= p.n_items || p.kpool == 0u || p.keep_blocks == 0u)
		return;

	const uint pos = (p.is_batched != 0u) ? positions[item] : (p.pos_base + item);
	const uint sid = (p.is_batched != 0u) ? slot_ids[item] : p.slot_id;
	const uint seq = pos + 1u;
	const uint np  = seq / p.kpool;
	if (np <= p.keep_blocks) {
		if (tid == 0u)
			sel_counts[item] = GLM5_DSA_DENSE_SENTINEL;
		return;
	}

	const uint ih = p.n_heads;
	const uint hd = p.head_dim;
	device const float *qi = q_idx + ulong(item) * ulong(ih) * ulong(hd);
	device const float *wi = w_idx + ulong(item) * ulong(ih);
	device const float *pl = pool + ulong(sid) * ulong(p.pool_slot_stride);
	device float *sc = scores + ulong(item) * ulong(p.max_blocks);

	/* 1. block scores */
	for (uint b = tid; b < np; b += tg_size) {
		device const float *kb = pl + ulong(b) * ulong(hd);
		float s = 0.0f;
		for (uint h = 0u; h < ih; h++) {
			device const float *qh = qi + ulong(h) * ulong(hd);
			float dot = 0.0f;
			for (uint d = 0u; d < hd; d++)
				dot = fma(qh[d], kb[d], dot);
			s = fma(wi[h] * p.w_scale, max(dot, 0.0f), s);
		}
		sc[b] = (s == 0.0f) ? 0.0f : s; /* never -0: ties are decided by the block index alone */
	}
	threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

	/* 2. radix select of the keep_blocks-th largest key */
	threadgroup atomic_uint hist[CINDER_SELECT_RADIX_BINS];
	threadgroup uint pick[2];
	threadgroup uint tot[32];
	uint prefix = 0u;
	uint mask   = 0u;
	uint k_rem  = p.keep_blocks;
	for (uint pass = 0u; pass < 4u; pass++) {
		const uint shift = 24u - 8u * pass;
		for (uint i = tid; i < CINDER_SELECT_RADIX_BINS; i += tg_size)
			atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (uint b = tid; b < np; b += tg_size) {
			const uint key = cinder_ordered_float_key(sc[b]);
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
	/* prefix is the key of the keep_blocks-th best block; k_rem blocks of exactly that key (lowest indices) are taken */

	/* 3. ascending-order compaction: every block above the threshold plus the first k_rem blocks equal to it */
	device uint *dst = sel_blocks + ulong(item) * ulong(p.keep_blocks);
	uint eq_before  = 0u;
	uint sel_before = 0u;
	for (uint base = 0u; base < np; base += tg_size) {
		const uint b     = base + tid;
		const bool valid = b < np;
		const uint key   = valid ? cinder_ordered_float_key(sc[b]) : 0u;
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
		sel_counts[item] = p.keep_blocks;
}

/*
 * mla_decode_sparse_splitk_p1. Grid: (n_heads, n_items, n_splits) TGs, 128 threads (4 simdgroups).
 *   Dynamic threadgroup(0): 4 * kv_lora * sizeof(float)
 *   As mla_decode_splitk_p1, but the keys of item t are the ones dsa_select_blocks chose: the attended key list is
 *   the tokens of sel_blocks[t][0, k_sel) in order, then the tail tokens [(seq / kpool) * kpool, seq); a dense
 *   item (sentinel count) attends [0, seq). Split s owns a contiguous run of that list. Partials (o_part, ml_part)
 *   have the layout mla_decode_splitk_p2 merges.
 */
template <uint KT>
inline void dsa_decode_rows(device const uchar                 *pool,
			    device const uint                  *bt,
			    constant Glm5DsaSparseDecodeParams &p,
			    device const uint                  *blocks,
			    bool                                dense,
			    uint                                k_sel,
			    uint                                tail_start,
			    uint                                u0,
			    uint                                u1,
			    thread const float                (&qa)[MLA_LANE_A],
			    thread const float                (&qp)[MLA_LANE_R],
			    thread float                      (&o)[MLA_LANE_A],
			    thread float                       &m_sg,
			    thread float                       &l_sg,
			    uint                                sg,
			    uint                                lane)
{
	const uint kvl      = p.kv_lora;
	const uint rope     = p.rope_dim;
	const uint sel_toks = k_sel * p.kpool;
	for (uint u = u0 + sg; u < u1; u += MLA_NSG) {
		uint s = u;
		if (!dense) {
			if (u < sel_toks)
				s = blocks[u / p.kpool] * p.kpool + (u % p.kpool);
			else
				s = tail_start + (u - sel_toks);
		}
		device const uchar *row = mla_row_src(pool, bt, s, p.row_bytes, p.is_paged);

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

kernel void mla_decode_sparse_splitk_p1(device const float                *q_abs        [[buffer(0)]],
					device const float                *q            [[buffer(1)]],
					device const uchar                *pool         [[buffer(2)]],
					device const uint                 *block_tables [[buffer(3)]],
					constant uint                     *slot_ids     [[buffer(4)]],
					constant uint                     *positions    [[buffer(5)]],
					device const uint                 *sel_blocks   [[buffer(6)]],
					device const uint                 *sel_counts   [[buffer(7)]],
					device float                      *o_part       [[buffer(8)]],
					device float2                     *ml_part      [[buffer(9)]],
					constant Glm5DsaSparseDecodeParams &p           [[buffer(10)]],
					threadgroup float                 *tg_o         [[threadgroup(0)]],
					uint3 tgid                                      [[threadgroup_position_in_grid]],
					uint  tid                                       [[thread_index_in_threadgroup]],
					uint  sg                                        [[simdgroup_index_in_threadgroup]],
					uint  lane                                      [[thread_index_in_simdgroup]])
{
	const uint h     = tgid.x;
	const uint t     = tgid.y;
	const uint split = tgid.z;
	if (h >= p.n_heads || t >= p.n_items || split >= p.n_splits)
		return;

	const uint sid     = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint seq_len = (p.is_batched != 0u) ? (positions[t] + 1u) : (p.pos_base + t + 1u);
	const uint k_sel   = sel_counts[t];
	const bool dense   = (k_sel == GLM5_DSA_DENSE_SENTINEL);
	const uint tail_start = (seq_len / p.kpool) * p.kpool;
	const uint total   = dense ? seq_len : (k_sel * p.kpool + (seq_len - tail_start));
	const uint per_split = (total + p.n_splits - 1u) / p.n_splits;
	const uint u0      = split * per_split;
	const ulong head_idx  = ulong(t) * ulong(p.n_heads) + ulong(h);
	const ulong split_idx = head_idx * ulong(p.n_splits) + ulong(split);
	const uint kvl     = p.kv_lora;

	if (u0 >= total) {
		if (tid == 0u)
			ml_part[split_idx] = float2(-INFINITY, 0.0f);
		return;
	}
	const uint u1 = min(total, u0 + per_split);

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

	device const uint *bt     = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);
	device const uint *blocks = sel_blocks + ulong(t) * ulong(p.keep_blocks);
	float m_sg = 0.0f;
	float l_sg = 0.0f;
	if (p.kv_type == KV_TYPE_F16)
		dsa_decode_rows<KV_TYPE_F16>(pool, bt, p, blocks, dense, k_sel, tail_start, u0, u1, qa, qp, o, m_sg, l_sg, sg, lane);
	else if (p.kv_type == KV_TYPE_BF16)
		dsa_decode_rows<KV_TYPE_BF16>(pool, bt, p, blocks, dense, k_sel, tail_start, u0, u1, qa, qp, o, m_sg, l_sg, sg, lane);
	else if (p.kv_type == KV_TYPE_F8_E4M3)
		dsa_decode_rows<KV_TYPE_F8_E4M3>(pool, bt, p, blocks, dense, k_sel, tail_start, u0, u1, qa, qp, o, m_sg, l_sg, sg, lane);
	else if (p.kv_type == KV_TYPE_Q8_0)
		dsa_decode_rows<KV_TYPE_Q8_0>(pool, bt, p, blocks, dense, k_sel, tail_start, u0, u1, qa, qp, o, m_sg, l_sg, sg, lane);
	else if (p.kv_type == KV_TYPE_Q4_0)
		dsa_decode_rows<KV_TYPE_Q4_0>(pool, bt, p, blocks, dense, k_sel, tail_start, u0, u1, qa, qp, o, m_sg, l_sg, sg, lane);
	else if (p.kv_type == KV_TYPE_TQ4)
		dsa_decode_rows<KV_TYPE_TQ4>(pool, bt, p, blocks, dense, k_sel, tail_start, u0, u1, qa, qp, o, m_sg, l_sg, sg, lane);
	else
		dsa_decode_rows<KV_TYPE_TQ3>(pool, bt, p, blocks, dense, k_sel, tail_start, u0, u1, qa, qp, o, m_sg, l_sg, sg, lane);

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
	for (uint kk = 0u; kk < MLA_NSG; kk++) {
		if (tg_l[kk] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[kk]) : tg_m[kk];
			have_m = true;
		}
	}
	float l_global = 0.0f;
	float sg_scale[MLA_NSG];
	for (uint kk = 0u; kk < MLA_NSG; kk++) {
		if (tg_l[kk] > 0.0f) {
			const float w = exp(tg_m[kk] - m_global);
			sg_scale[kk] = w;
			l_global += tg_l[kk] * w;
		} else {
			sg_scale[kk] = 0.0f;
		}
	}
	if (tid == 0u)
		ml_part[split_idx] = float2(have_m ? m_global : -INFINITY, l_global);

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	device float *o_dst = o_part + split_idx * ulong(kvl);
	for (uint i = tid; i < kvl; i += MLA_THREADS) {
		float acc = 0.0f;
		for (uint kk = 0u; kk < MLA_NSG; kk++)
			acc = fma(tg_o[kk * kvl + i], sg_scale[kk], acc);
		o_dst[i] = acc * inv_l;
	}
}

#endif /* CINDER_ENGINE_GLM5_OPS_METAL */
