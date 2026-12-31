/*
 * Cinder: kernels/metal/attn/metal_deltanet.metal
 *
 * Gated DeltaNet Conv1d + SiLU and token-by-token recurrence kernels for Metal 3.1.
 */
#ifndef CINDER_ENGINE_METAL_DELTANET_METAL
#define CINDER_ENGINE_METAL_DELTANET_METAL

/* -------------------------------------------------------------------------- */
/* 8. Gated DeltaNet: Conv1d + Recurrence + History                           */
/* -------------------------------------------------------------------------- */

inline float deltanet_conv1d_step_general(device float       *cs,
					  device const float *wc,
					  float               x_cur,
					  uint                conv_hist)
{
	if (conv_hist == 0u)
		return silu_f32(x_cur * wc[0]);
	float acc = 0.0f;
	for (uint m = 0u; m < conv_hist; m++)
		acc = fma(cs[m], wc[m], acc);
	acc = fma(x_cur, wc[conv_hist], acc);
	for (uint m = 0u; m + 1u < conv_hist; m++)
		cs[m] = cs[m + 1u];
	cs[conv_hist - 1u] = x_cur;
	return silu_f32(acc);
}

kernel void deltanet_conv1d_silu(device const float  *qkv_in     [[buffer(0)]],
				 device const float  *conv_w     [[buffer(1)]],
				 device float        *conv_state [[buffer(2)]],
				 device float        *qkv_out    [[buffer(3)]],
				 constant Conv1dParams &p        [[buffer(4)]],
				 device float        *hist_conv  [[buffer(5)]],
				 uint c                          [[thread_position_in_grid]])
{
	if (c >= p.qkv_dim)
		return;

	const uint conv_k    = p.conv_k;
	const uint conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const ulong slot_stride = ulong(p.qkv_dim) * ulong(conv_hist);
	device const float *wc = conv_w + ulong(c) * ulong(conv_k);

	if (conv_k == 4u) {
		device float *cs = conv_state + ulong(c) * 3ul;
		float s0 = cs[0];
		float s1 = cs[1];
		float s2 = cs[2];
		const float w0 = wc[0];
		const float w1 = wc[1];
		const float w2 = wc[2];
		const float w3 = wc[3];

		for (uint t = 0u; t < p.n_tokens; t++) {
			const ulong idx = ulong(t) * ulong(p.qkv_dim) + ulong(c);
			const float x_cur = qkv_in[idx];
			const float acc = fma(x_cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
			s0 = s1;
			s1 = s2;
			s2 = x_cur;
			qkv_out[idx] = silu_f32(acc);
			const uint slot = p.hist_slot_offset + t;
			if (p.record_history != 0u && slot < p.max_hist_slots) {
				device float *hs = hist_conv + ulong(slot) * slot_stride + ulong(c) * 3ul;
				hs[0] = s0;
				hs[1] = s1;
				hs[2] = s2;
			}
		}
		cs[0] = s0;
		cs[1] = s1;
		cs[2] = s2;
		return;
	}

	device float *cs = conv_state + ulong(c) * ulong(conv_hist);
	for (uint t = 0u; t < p.n_tokens; t++) {
		const ulong idx = ulong(t) * ulong(p.qkv_dim) + ulong(c);
		qkv_out[idx] = deltanet_conv1d_step_general(cs, wc, qkv_in[idx], conv_hist);
		if (conv_hist > 0u) {
			const uint slot = p.hist_slot_offset + t;
			if (p.record_history != 0u && slot < p.max_hist_slots) {
				device float *hs = hist_conv + ulong(slot) * slot_stride + ulong(c) * ulong(conv_hist);
				for (uint m = 0u; m < conv_hist; m++)
					hs[m] = cs[m];
			}
		}
	}
}

kernel void deltanet_conv1d_silu_batched(device const float    *qkv_in     [[buffer(0)]],
					 device const float    *conv_w     [[buffer(1)]],
					 device float          *conv_state [[buffer(2)]],
					 device float          *qkv_out    [[buffer(3)]],
					 constant Conv1dParams &p          [[buffer(4)]],
					 constant uint         *slot_ids   [[buffer(5)]],
					 uint2 gid                         [[thread_position_in_grid]])
{
	const uint c = gid.x;
	const uint t = gid.y;
	if (c >= p.qkv_dim || t >= p.n_tokens)
		return;

	const uint conv_k      = p.conv_k;
	const uint conv_hist   = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const ulong slot_stride = ulong(p.qkv_dim) * ulong(conv_hist);
	const ulong slot_base  = ulong(slot_ids[t]) * slot_stride;
	device const float *wc = conv_w + ulong(c) * ulong(conv_k);
	const ulong idx        = ulong(t) * ulong(p.qkv_dim) + ulong(c);
	const float x_cur      = qkv_in[idx];

	if (conv_k == 4u) {
		device float *cs = conv_state + slot_base + ulong(c) * 3ul;
		const float s0 = cs[0];
		const float s1 = cs[1];
		const float s2 = cs[2];
		const float acc = fma(x_cur, wc[3], fma(s2, wc[2], fma(s1, wc[1], s0 * wc[0])));
		cs[0] = s1;
		cs[1] = s2;
		cs[2] = x_cur;
		qkv_out[idx] = silu_f32(acc);
		return;
	}

	device float *cs = conv_state + slot_base + ulong(c) * ulong(conv_hist);
	qkv_out[idx] = deltanet_conv1d_step_general(cs, wc, x_cur, conv_hist);
}

template <bool RECORD_HISTORY>
inline void deltanet_recurrence_step(device const float      *qkv_conv,
				     device const float      *z_all,
				     device const float      *a_all,
				     device const float      *b_all,
				     device const float      *ssm_dt_bias,
				     device const float      *ssm_a,
				     device const float      *ssm_norm_w,
				     device uchar            *delta_s,
				     ulong                    delta_s_head_elem,
				     device float            *y_out,
				     device uchar            *hist_s,
				     ulong                    hist_s_head_elem,
				     constant DeltaNetParams &p,
				     threadgroup float       *tg_mem,
				     threadgroup float       *tg_red0,
				     threadgroup float       *tg_red1,
				     uint vh,
				     uint t,
				     bool rec,
				     uint tid,
				     uint tg_size,
				     uint sg,
				     uint lane,
				     uint n_sg)
{
	threadgroup float *q_sh = tg_mem;
	threadgroup float *k_sh = tg_mem + p.k_dim;
	threadgroup float *y_sh = tg_mem + 2u * p.k_dim;

	const uint qk_total = p.k_heads * p.k_dim;
	const uint kh_rep   = (p.k_heads > 0u && p.v_heads >= p.k_heads) ? (p.v_heads / p.k_heads) : 1u;
	const uint kh       = (p.k_heads > 0u)
		? ((p.v_head_interleaved != 0u) ? ((vh / kh_rep) % p.k_heads) : (vh % p.k_heads))
		: 0u;
	const float q_scale = rsqrt(float(p.k_dim));
	const uint k_dim4   = p.k_dim & ~3u;

	device const float *qkv_t = qkv_conv + ulong(t) * ulong(p.qkv_dim);
	device const float *qh_in = qkv_t + ulong(kh) * ulong(p.k_dim);
	device const float *kh_in = qkv_t + ulong(qk_total) + ulong(kh) * ulong(p.k_dim);
	device const float *vh_in = qkv_t + ulong(2u * qk_total) + ulong(vh) * ulong(p.v_dim);

	/* 1. Cooperatively load and L2-normalize Q[kh] and K[kh] */
	float q_ss = 0.0f;
	float k_ss = 0.0f;
	for (uint i = tid; i < p.k_dim; i += tg_size) {
		const float qv = qh_in[i];
		const float kv = kh_in[i];
		q_sh[i] = qv;
		k_sh[i] = kv;
		q_ss = fma(qv, qv, q_ss);
		k_ss = fma(kv, kv, k_ss);
	}
	q_ss = simd_sum(q_ss);
	k_ss = simd_sum(k_ss);
	if (lane == 0u) {
		tg_red0[sg] = q_ss;
		tg_red1[sg] = k_ss;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vq = (lane < n_sg) ? tg_red0[lane] : 0.0f;
		float vk = (lane < n_sg) ? tg_red1[lane] : 0.0f;
		vq = simd_sum(vq);
		vk = simd_sum(vk);
		if (lane == 0u) {
			tg_red0[0] = q_scale * rsqrt(vq + 1e-6f);
			tg_red1[0] = rsqrt(vk + 1e-6f);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float q_inv = tg_red0[0];
	const float k_inv = tg_red1[0];
	for (uint i = tid; i < p.k_dim; i += tg_size) {
		q_sh[i] *= q_inv;
		k_sh[i] *= k_inv;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 2. Per-head decay and beta scalars */
	const float a_in  = a_all[ulong(t) * ulong(p.v_heads) + ulong(vh)] + ssm_dt_bias[vh];
	const float sp    = softplus_f32(a_in);
	const float decay = exp(ssm_a[vh] * sp);
	const float beta  = sigmoid_f32(b_all[ulong(t) * ulong(p.v_heads) + ulong(vh)]);

	/* 3. State decay, prediction, rank-1 delta update, Q readout, optional history ring */
	float y_ss = 0.0f;
	const ulong vd = ulong(p.v_dim);
	for (uint j = tid; j < p.v_dim; j += tg_size) {
		const ulong s_col_elem = delta_s_head_elem + ulong(j);
		float pred_raw = 0.0f;
		uint i = 0u;
		for (; i < k_dim4; i += 4u) {
			pred_raw = fma(state_load_f32(delta_s, s_col_elem + ulong(i + 0u) * vd, p.state_is_bf16), k_sh[i + 0u], pred_raw);
			pred_raw = fma(state_load_f32(delta_s, s_col_elem + ulong(i + 1u) * vd, p.state_is_bf16), k_sh[i + 1u], pred_raw);
			pred_raw = fma(state_load_f32(delta_s, s_col_elem + ulong(i + 2u) * vd, p.state_is_bf16), k_sh[i + 2u], pred_raw);
			pred_raw = fma(state_load_f32(delta_s, s_col_elem + ulong(i + 3u) * vd, p.state_is_bf16), k_sh[i + 3u], pred_raw);
		}
		for (; i < p.k_dim; i++)
			pred_raw = fma(state_load_f32(delta_s, s_col_elem + ulong(i) * vd, p.state_is_bf16), k_sh[i], pred_raw);

		const float pred  = pred_raw * decay;
		const float delta = beta * (vh_in[j] - pred);
		float y_val = 0.0f;
		const ulong h_col_elem = (RECORD_HISTORY && rec) ? (hist_s_head_elem + ulong(j)) : 0ul;

		i = 0u;
		for (; i < k_dim4; i += 4u) {
			const ulong o0 = ulong(i + 0u) * vd;
			const ulong o1 = ulong(i + 1u) * vd;
			const ulong o2 = ulong(i + 2u) * vd;
			const ulong o3 = ulong(i + 3u) * vd;
			const float sn0 = fma(state_load_f32(delta_s, s_col_elem + o0, p.state_is_bf16), decay, k_sh[i + 0u] * delta);
			const float sn1 = fma(state_load_f32(delta_s, s_col_elem + o1, p.state_is_bf16), decay, k_sh[i + 1u] * delta);
			const float sn2 = fma(state_load_f32(delta_s, s_col_elem + o2, p.state_is_bf16), decay, k_sh[i + 2u] * delta);
			const float sn3 = fma(state_load_f32(delta_s, s_col_elem + o3, p.state_is_bf16), decay, k_sh[i + 3u] * delta);
			state_store_f32(delta_s, s_col_elem + o0, sn0, p.state_is_bf16);
			state_store_f32(delta_s, s_col_elem + o1, sn1, p.state_is_bf16);
			state_store_f32(delta_s, s_col_elem + o2, sn2, p.state_is_bf16);
			state_store_f32(delta_s, s_col_elem + o3, sn3, p.state_is_bf16);
			if (RECORD_HISTORY && rec) {
				state_store_f32(hist_s, h_col_elem + o0, sn0, p.state_is_bf16);
				state_store_f32(hist_s, h_col_elem + o1, sn1, p.state_is_bf16);
				state_store_f32(hist_s, h_col_elem + o2, sn2, p.state_is_bf16);
				state_store_f32(hist_s, h_col_elem + o3, sn3, p.state_is_bf16);
			}
			y_val = fma(sn0, q_sh[i + 0u], y_val);
			y_val = fma(sn1, q_sh[i + 1u], y_val);
			y_val = fma(sn2, q_sh[i + 2u], y_val);
			y_val = fma(sn3, q_sh[i + 3u], y_val);
		}
		for (; i < p.k_dim; i++) {
			const ulong oi = ulong(i) * vd;
			const float sn = fma(state_load_f32(delta_s, s_col_elem + oi, p.state_is_bf16), decay, k_sh[i] * delta);
			state_store_f32(delta_s, s_col_elem + oi, sn, p.state_is_bf16);
			if (RECORD_HISTORY && rec)
				state_store_f32(hist_s, h_col_elem + oi, sn, p.state_is_bf16);
			y_val = fma(sn, q_sh[i], y_val);
		}
		y_sh[j] = y_val;
		y_ss = fma(y_val, y_val, y_ss);
	}

	/* 4. Per-head RMSNorm with ssm_norm_w and SiLU(z) or Sigmoid(z) gating */
	y_ss = simd_sum(y_ss);
	if (lane == 0u)
		tg_red0[sg] = y_ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vy = (lane < n_sg) ? tg_red0[lane] : 0.0f;
		vy = simd_sum(vy);
		if (lane == 0u)
			tg_red0[0] = rsqrt(vy / float(p.v_dim) + p.rms_eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float y_inv = tg_red0[0];
	const ulong out_base = ulong(t) * ulong(p.inner_dim) + ulong(vh) * ulong(p.v_dim);
	for (uint j = tid; j < p.v_dim; j += tg_size) {
		const float z_val = z_all[out_base + j];
		const float g_val = (p.gate_sigmoid != 0u) ? sigmoid_f32(z_val) : silu_f32(z_val);
		y_out[out_base + j] = y_sh[j] * y_inv * ssm_norm_w[j] * g_val;
	}
}

kernel void deltanet_recurrence_norm(device const float    *qkv_conv    [[buffer(0)]],
				     device const float    *z_all       [[buffer(1)]],
				     device const float    *a_all       [[buffer(2)]],
				     device const float    *b_all       [[buffer(3)]],
				     device const float    *ssm_dt_bias [[buffer(4)]],
				     device const float    *ssm_a       [[buffer(5)]],
				     device const float    *ssm_norm_w  [[buffer(6)]],
				     device uchar          *delta_s     [[buffer(7)]],
				     device float          *y_out       [[buffer(8)]],
				     constant DeltaNetParams &p         [[buffer(9)]],
				     device uchar          *hist_s      [[buffer(10)]],
				     threadgroup float     *tg_mem      [[threadgroup(0)]],
				     uint vh                            [[threadgroup_position_in_grid]],
				     uint tid                           [[thread_index_in_threadgroup]],
				     uint tg_size                       [[threads_per_threadgroup]],
				     uint sg                            [[simdgroup_index_in_threadgroup]],
				     uint lane                          [[thread_index_in_simdgroup]],
				     uint n_sg                          [[simdgroups_per_threadgroup]])
{
	if (vh >= p.v_heads)
		return;

	threadgroup float tg_red0[32];
	threadgroup float tg_red1[32];

	const ulong head_s_size = ulong(p.k_dim) * ulong(p.v_dim);
	const ulong s_base      = ulong(vh) * head_s_size;
	const ulong slot_s_size = ulong(p.v_heads) * head_s_size;
	for (uint t = 0u; t < p.n_tokens; t++) {
		const uint slot = p.hist_slot_offset + t;
		const bool rec  = (p.record_history != 0u && slot < p.max_hist_slots);
		const ulong hist_s_head_elem = rec ? (ulong(slot) * slot_s_size + s_base) : s_base;
		deltanet_recurrence_step<true>(qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
					       delta_s, s_base, y_out, rec ? hist_s : delta_s, hist_s_head_elem, p,
					       tg_mem, tg_red0, tg_red1, vh, t, rec,
					       tid, tg_size, sg, lane, n_sg);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

kernel void deltanet_recurrence_norm_batched(device const float      *qkv_conv    [[buffer(0)]],
					     device const float      *z_all       [[buffer(1)]],
					     device const float      *a_all       [[buffer(2)]],
					     device const float      *b_all       [[buffer(3)]],
					     device const float      *ssm_dt_bias [[buffer(4)]],
					     device const float      *ssm_a       [[buffer(5)]],
					     device const float      *ssm_norm_w  [[buffer(6)]],
					     device uchar            *delta_s     [[buffer(7)]],
					     device float            *y_out       [[buffer(8)]],
					     constant DeltaNetParams &p           [[buffer(9)]],
					     constant uint           *slot_ids    [[buffer(10)]],
					     threadgroup float       *tg_mem      [[threadgroup(0)]],
					     uint2 tgid                           [[threadgroup_position_in_grid]],
					     uint  tid                            [[thread_index_in_threadgroup]],
					     uint2 tg_size2                       [[threads_per_threadgroup]],
					     uint  sg                             [[simdgroup_index_in_threadgroup]],
					     uint  lane                           [[thread_index_in_simdgroup]],
					     uint  n_sg                           [[simdgroups_per_threadgroup]])
{
	const uint vh = tgid.x;
	const uint t  = tgid.y;
	if (vh >= p.v_heads || t >= p.n_tokens)
		return;

	threadgroup float tg_red0[32];
	threadgroup float tg_red1[32];

	const ulong head_s_size = ulong(p.k_dim) * ulong(p.v_dim);
	const ulong slot_s_size = ulong(p.v_heads) * head_s_size;
	const ulong s_head_elem = ulong(slot_ids[t]) * slot_s_size + ulong(vh) * head_s_size;

	deltanet_recurrence_step<false>(qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
					delta_s, s_head_elem, y_out, delta_s, s_head_elem, p,
					tg_mem, tg_red0, tg_red1, vh, t, false,
					tid, tg_size2.x * tg_size2.y, sg, lane, n_sg);
}

#endif /* CINDER_ENGINE_METAL_DELTANET_METAL */
