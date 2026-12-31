/*
 * Cinder: kernels/metal/models/qwen4_mhc_ops.metal
 *
 * Qwen4Exp mHC (Low-Rank Hyper-Connections) kernels for Metal 3.1.
 */
#ifndef CINDER_ENGINE_METAL_QWEN4_MHC_OPS_METAL
#define CINDER_ENGINE_METAL_QWEN4_MHC_OPS_METAL

/* 11. Qwen4Exp mHC (Low-Rank Hyper-Connections) Kernels                      */
/* -------------------------------------------------------------------------- */

kernel void mhc_broadcast_embed(device const float         *emb    [[buffer(0)]],
				device float               *res_hc [[buffer(1)]],
				constant MhcBroadcastParams &p     [[buffer(2)]],
				uint gid                           [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.hc_mult * p.d_model;
	if (gid >= total)
		return;
	const uint d  = gid % p.d_model;
	const uint tc = gid / p.d_model;
	const uint t  = tc / p.hc_mult;
	res_hc[gid] = emb[ulong(t) * ulong(p.d_model) + ulong(d)];
}

/*
 * mhc_rmsnorm: per-stream RMSNorm with stream-specific weight w_norm [hc_mult, d_model]
 *   Grid: (n_tokens * hc_mult, 1, 1) TGs, <= 256 threads
 */
kernel void mhc_rmsnorm(device const float       *res_hc [[buffer(0)]],
			device const float       *w_norm [[buffer(1)]],
			device float             *xn     [[buffer(2)]],
			constant MhcRmsNormParams &p     [[buffer(3)]],
			uint row                         [[threadgroup_position_in_grid]],
			uint tid                         [[thread_index_in_threadgroup]],
			uint tg_size                     [[threads_per_threadgroup]],
			uint sg                          [[simdgroup_index_in_threadgroup]],
			uint lane                        [[thread_index_in_simdgroup]],
			uint n_sg                        [[simdgroups_per_threadgroup]])
{
	const uint n_rows = p.n_tokens * p.hc_mult;
	if (row >= n_rows)
		return;

	const uint c = row % p.hc_mult;
	device const float *xr = res_hc + ulong(p.x_elem_offset) + ulong(row) * ulong(p.d_model);
	device const float *wr = w_norm + ulong(c) * ulong(p.d_model);
	device float       *yr = xn + ulong(row) * ulong(p.d_model);

	float ss = 0.0f;
	for (uint i = tid; i < p.d_model; i += tg_size) {
		const float v = xr[i];
		ss = fma(v, v, ss);
	}
	ss = simd_sum(ss);
	threadgroup float tg_sum[32];
	if (lane == 0u)
		tg_sum[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float val = (lane < n_sg) ? tg_sum[lane] : 0.0f;
		val = simd_sum(val);
		if (lane == 0u)
			tg_sum[0] = rsqrt(val / float(p.d_model) + p.eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float inv = tg_sum[0];
	for (uint i = tid; i < p.d_model; i += tg_size)
		yr[i] = xr[i] * inv * wr[i];
}

/*
 * mhc_split_scale_silu:
 *   If is_fused != 0: reads fused [n_tokens, low_rank + hc_mult], writes:
 *     lo[t, i]     = silu(fused[t, i] / hc_mult)
 *     inject[t, c] = fused[t, low_rank + c] / hc_mult
 *   If is_fused == 0: in-place scales lo by 1/hc_mult + silu, and if has_inject != 0
 *     scales inject by 1/hc_mult.
 */
kernel void mhc_split_scale_silu(device const float         *fused  [[buffer(0)]],
				 device float               *lo     [[buffer(1)]],
				 device float               *inject [[buffer(2)]],
				 constant MhcScaleSiluParams &p     [[buffer(3)]],
				 uint gid                           [[thread_position_in_grid]])
{
	const float inv_hc = 1.0f / float(p.hc_mult);
	if (p.is_fused != 0u) {
		const uint row_w = p.low_rank + p.hc_mult;
		const uint total = p.n_tokens * row_w;
		if (gid >= total)
			return;
		const uint t = gid / row_w;
		const uint c = gid % row_w;
		const float v = fused[gid] * inv_hc;
		if (c < p.low_rank)
			lo[ulong(t) * ulong(p.low_rank) + ulong(c)] = silu_f32(v);
		else if (p.has_inject != 0u)
			inject[ulong(t) * ulong(p.hc_mult) + ulong(c - p.low_rank)] = v;
	} else {
		const uint n_lo = p.n_tokens * p.low_rank;
		const uint n_in = (p.has_inject != 0u) ? (p.n_tokens * p.hc_mult) : 0u;
		if (gid < n_lo)
			lo[gid] = silu_f32(lo[gid] * inv_hc);
		else if (gid < n_lo + n_in)
			inject[gid - n_lo] *= inv_hc;
	}
}

/*
 * mhc_mix_gated:
 *   mixed[t, d] = (1 / hc_mult) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d])
 */
kernel void mhc_mix_gated(device const float        *xn    [[buffer(0)]],
			  device const float        *gate  [[buffer(1)]],
			  device float              *mixed [[buffer(2)]],
			  constant MhcMixGatedParams &p    [[buffer(3)]],
			  uint gid                         [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.d_model;
	if (gid >= total)
		return;

	const uint t = gid / p.d_model;
	const uint d = gid % p.d_model;
	const ulong t_base = ulong(t) * ulong(p.hc_mult) * ulong(p.d_model) + ulong(d);
	float acc = 0.0f;
	for (uint c = 0u; c < p.hc_mult; c++) {
		const ulong idx = t_base + ulong(c) * ulong(p.d_model);
		acc = fma(xn[idx], sigmoid_f32(gate[idx]), acc);
	}
	mixed[gid] = acc / float(p.hc_mult);
}

/*
 * mhc_post_combine:
 *   res_hc[t, c, d] += (2.0f * sigmoid(inject[t, c])) * block_out[t, d]
 */
kernel void mhc_post_combine(device float             *res_hc    [[buffer(0)]],
			     device const float       *block_out [[buffer(1)]],
			     device const float       *inject    [[buffer(2)]],
			     constant MhcCombineParams &p        [[buffer(3)]],
			     uint gid                            [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.hc_mult * p.d_model;
	if (gid >= total)
		return;

	const uint d  = gid % p.d_model;
	const uint tc = gid / p.d_model;
	const uint t  = tc / p.hc_mult;
	const float scale = 2.0f * sigmoid_f32(inject[tc]);
	res_hc[gid] = fma(scale, block_out[ulong(t) * ulong(p.d_model) + ulong(d)], res_hc[gid]);
}

kernel void mhc_mean_collapse(device const float        *res_hc [[buffer(0)]],
			      device float              *out    [[buffer(1)]],
			      constant MhcBroadcastParams &p    [[buffer(2)]],
			      uint gid                          [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.d_model;
	if (gid >= total)
		return;
	const uint t = gid / p.d_model;
	const uint d = gid % p.d_model;
	const ulong base = ulong(t) * ulong(p.hc_mult) * ulong(p.d_model) + ulong(d);
	float acc = 0.0f;
	for (uint c = 0u; c < p.hc_mult; c++)
		acc += res_hc[base + ulong(c) * ulong(p.d_model)];
	out[gid] = acc / float(p.hc_mult);
}

/* -------------------------------------------------------------------------- */

#endif /* CINDER_ENGINE_METAL_QWEN4_MHC_OPS_METAL */
