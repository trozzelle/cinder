/*
 * Cinder: kernels/metal/models/qwen4_ple_ops.metal
 *
 * Qwen4Exp PLE (Per-Layer N-Gram Hash Embeddings) kernels for Metal 3.1.
 */
#ifndef CINDER_ENGINE_METAL_QWEN4_PLE_OPS_METAL
#define CINDER_ENGINE_METAL_QWEN4_PLE_OPS_METAL

/* 13. Qwen4Exp PLE (Per-Layer N-Gram Hash Embeddings) Kernels                */
/* -------------------------------------------------------------------------- */

/*
 * ple_gate_value:
 *   Grid: (hc_mult * n_groups, n_tokens, 1) TGs, <= 256 threads
 *   Grouped RMSNorm on ple_key & hidden -> signed-sqrt sigmoid gate -> ple_value * gate
 */
kernel void ple_gate_value(device const float         *ple_key   [[buffer(0)]],
			   device const float         *ple_val   [[buffer(1)]],
			   device const float         *hidden    [[buffer(2)]],
			   device const float         *k_norm_w  [[buffer(3)]],
			   device const float         *h_norm_w  [[buffer(4)]],
			   device float               *gated_out [[buffer(5)]],
			   constant PleGateValueParams &p        [[buffer(6)]],
			   uint2 tgid                            [[threadgroup_position_in_grid]],
			   uint  tid                             [[thread_index_in_threadgroup]],
			   uint2 tg_size2                        [[threads_per_threadgroup]],
			   uint  sg                              [[simdgroup_index_in_threadgroup]],
			   uint  lane                            [[thread_index_in_simdgroup]],
			   uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint cg = tgid.x;
	const uint t  = tgid.y;
	if (cg >= p.hc_mult * p.n_groups || t >= p.n_tokens)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint c         = cg / p.n_groups;
	const uint g         = cg % p.n_groups;
	const uint group_dim = p.d_model / p.n_groups;
	const uint key_c     = (p.key_streams > 1u) ? c : 0u;

	const ulong g_off = ulong(g) * ulong(group_dim);
	device const float *kv = ple_key + (ulong(t) * ulong(p.key_streams) + ulong(key_c)) * ulong(p.d_model) + g_off;
	device const float *hv = hidden  + (ulong(t) * ulong(p.hc_mult)     + ulong(c))     * ulong(p.d_model) + g_off;
	device const float *vv = ple_val +  ulong(t) * ulong(p.d_model) + g_off;
	device float       *dv = gated_out + (ulong(t) * ulong(p.hc_mult) + ulong(c)) * ulong(p.d_model) + g_off;

	threadgroup float tg_k[32];
	threadgroup float tg_h[32];
	threadgroup float tg_dot[32];

	float k_ss = 0.0f;
	float h_ss = 0.0f;
	for (uint i = tid; i < group_dim; i += tg_size) {
		const float kf = kv[i];
		const float hf = hv[i];
		k_ss = fma(kf, kf, k_ss);
		h_ss = fma(hf, hf, h_ss);
	}
	k_ss = simd_sum(k_ss);
	h_ss = simd_sum(h_ss);
	if (lane == 0u) {
		tg_k[sg] = k_ss;
		tg_h[sg] = h_ss;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vk = (lane < n_sg) ? tg_k[lane] : 0.0f;
		float vh = (lane < n_sg) ? tg_h[lane] : 0.0f;
		vk = simd_sum(vk);
		vh = simd_sum(vh);
		if (lane == 0u) {
			tg_k[0] = rsqrt(vk / float(group_dim) + p.eps);
			tg_h[0] = rsqrt(vh / float(group_dim) + p.eps);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float k_inv = tg_k[0];
	const float h_inv = tg_h[0];
	const ulong kn_base = (p.k_norm_per_stream != 0u ? ulong(c) * ulong(p.d_model) : 0ul) + g_off;
	const ulong hn_base = (p.h_norm_per_stream != 0u ? ulong(c) * ulong(p.d_model) : 0ul) + g_off;

	float dot_kh = 0.0f;
	for (uint i = tid; i < group_dim; i += tg_size) {
		float kn = kv[i] * k_inv;
		float hn = hv[i] * h_inv;
		if (p.has_k_norm != 0u)
			kn *= k_norm_w[kn_base + i];
		if (p.has_h_norm != 0u)
			hn *= h_norm_w[hn_base + i];
		dot_kh = fma(kn, hn, dot_kh);
	}
	dot_kh = simd_sum(dot_kh);
	if (lane == 0u)
		tg_dot[sg] = dot_kh;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vd = (lane < n_sg) ? tg_dot[lane] : 0.0f;
		vd = simd_sum(vd);
		if (lane == 0u) {
			const float z = vd * rsqrt(float(group_dim));
			const float sgn = (z > 0.0f) ? 1.0f : ((z < 0.0f) ? -1.0f : 0.0f);
			tg_dot[0] = sigmoid_f32(sgn * sqrt(max(fabs(z), 1e-6f)));
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float gate = tg_dot[0];
	for (uint i = tid; i < group_dim; i += tg_size)
		dv[i] = vv[i] * gate;
}

/*
 * ple_dilated_conv1d_silu:
 *   Grid: 1D over ch in [0, channels)
 *   Dilated causal depthwise conv1d (dilation = ple_ngram_size) with rolling
 *   ple_conv_state [channels, (conv_k - 1) * dilation] + optional hist_ple_conv[slot].
 */
kernel void ple_dilated_conv1d_silu(device const float    *x_in          [[buffer(0)]],
				    device const float    *conv_w        [[buffer(1)]],
				    device float          *conv_state    [[buffer(2)]],
				    device float          *x_out         [[buffer(3)]],
				    constant PleConvParams &p            [[buffer(4)]],
				    device float          *hist_ple_conv [[buffer(5)]],
				    uint ch                              [[thread_position_in_grid]])
{
	if (ch >= p.channels)
		return;

	const uint conv_k   = p.conv_k;
	const uint dil      = (p.dilation > 0u) ? p.dilation : 1u;
	const uint hist_len = (conv_k > 1u) ? ((conv_k - 1u) * dil) : 0u;
	const ulong slot_stride = ulong(p.channels) * ulong(hist_len);
	device const float *wc = conv_w + ulong(ch) * ulong(conv_k);
	device float       *cs = conv_state + ulong(ch) * ulong(hist_len);

	for (uint t = 0u; t < p.n_tokens; t++) {
		const ulong idx   = ulong(t) * ulong(p.channels) + ulong(ch);
		const float x_cur = x_in[idx];
		float acc = 0.0f;
		if (hist_len > 0u) {
			for (uint m = 0u; m + 1u < conv_k; m++)
				acc = fma(cs[m * dil], wc[m], acc);
			acc = fma(x_cur, wc[conv_k - 1u], acc);
			for (uint i = 0u; i + 1u < hist_len; i++)
				cs[i] = cs[i + 1u];
			cs[hist_len - 1u] = x_cur;
			const uint slot = p.hist_slot_offset + t;
			if (p.record_history != 0u && slot < p.max_hist_slots) {
				device float *hs = hist_ple_conv + ulong(slot) * slot_stride + ulong(ch) * ulong(hist_len);
				for (uint i = 0u; i < hist_len; i++)
					hs[i] = cs[i];
			}
		} else {
			acc = x_cur * wc[0];
		}
		x_out[idx] = silu_f32(acc);
	}
}

kernel void ple_add_residual(device float         *hidden   [[buffer(0)]],
			     device const float   *gated    [[buffer(1)]],
			     device const float   *conv_out [[buffer(2)]],
			     constant PleAddParams &p       [[buffer(3)]],
			     uint gid                       [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.hc_mult * p.d_model;
	if (gid >= total)
		return;

	const uint d  = gid % p.d_model;
	const uint tc = gid / p.d_model;
	const uint t  = tc / p.hc_mult;
	const ulong c_idx = (p.conv_streams > 1u)
			    ? ulong(gid)
			    : (ulong(t) * ulong(p.d_model) + ulong(d));
	hidden[gid] += gated[gid] + conv_out[c_idx];
}

#endif /* CINDER_ENGINE_METAL_QWEN4_PLE_OPS_METAL */
