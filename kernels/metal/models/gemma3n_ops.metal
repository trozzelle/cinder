/*
 * Cinder: engine/kernels/gemma3n_ops.metal
 *
 * Gemma 3n text kernels: AltUp (expand / unembed magnitude matching, predict,
 * correct, per-layer-embedding injection into the inactive streams), Laurel
 * residual combine and Gaussian Top-K activation sparsity fused with GeGLU.
 *
 * Included by metal_ops.metal after gelu_tanh_f32() and rmsnorm_row_inv() are
 * defined. Every kernel is FP32 and reduction-free across threadgroups: one
 * threadgroup per token with simd_sum + threadgroup scratch (no atomics).
 */
#ifndef CINDER_ENGINE_GEMMA3N_OPS_METAL
#define CINDER_ENGINE_GEMMA3N_OPS_METAL

/* Largest AltUp stream count (ModelConfig::has_altup bounds altup_num_inputs to [2, 16]). */
#define GM3N_MAX_STREAMS 16u

/*
 * Strided row copy used both to pull stream s of [T, p, d] into a dense [T, d]
 * (extract) and to push a dense [T, d] into stream s of [T, p, d] (store, with
 * optional destination row remap for inject_token_embeddings).
 */
kernel void altup_extract_stream_f32(device const float    *src  [[buffer(0)]],
				     device float          *dst  [[buffer(1)]],
				     device const uint     *rows [[buffer(2)]],
				     constant AltUpCopyParams &p [[buffer(3)]],
				     uint gid                    [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_tokens) * ulong(p.d);
	if (ulong(gid) >= total)
		return;
	const uint t   = gid / p.d;
	const uint i   = gid - t * p.d;
	const uint row = (p.has_rows != 0u) ? rows[t] : t;
	dst[ulong(row) * ulong(p.dst_stride) + ulong(p.dst_off) + ulong(i)] =
		src[ulong(t) * ulong(p.src_stride) + ulong(p.src_off) + ulong(i)];
}

/*
 * target_mag = sqrt(mean(ref^2)); new_mag = sqrt(max(mean(proj^2), 1e-5));
 * dst (+)= proj * (target_mag / new_mag). One threadgroup per token.
 */
kernel void altup_mag_norm_store_f32(device const float *ref_rows [[buffer(0)]],
				     device const float *proj     [[buffer(1)]],
				     device float       *dst      [[buffer(2)]],
				     device const uint  *rows     [[buffer(3)]],
				     constant AltUpMagNormParams &p [[buffer(4)]],
				     uint tgid                    [[threadgroup_position_in_grid]],
				     uint tid                     [[thread_index_in_threadgroup]],
				     uint tg_size                 [[threads_per_threadgroup]],
				     uint sg                      [[simdgroup_index_in_threadgroup]],
				     uint lane                    [[thread_index_in_simdgroup]],
				     uint n_sg                    [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_tokens)
		return;
	device const float *rr = ref_rows + ulong(tgid) * ulong(p.ref_stride);
	device const float *pr = proj + ulong(tgid) * ulong(p.d);
	const uint row         = (p.has_rows != 0u) ? rows[tgid] : tgid;
	device float *dr = dst + ulong(row) * ulong(p.dst_stride) + ulong(p.dst_off);

	threadgroup float tg_ref[32];
	threadgroup float tg_prj[32];
	float sr = 0.0f;
	float sp = 0.0f;
	for (uint i = tid; i < p.d; i += tg_size) {
		const float a = rr[i];
		const float b = pr[i];
		sr            = fma(a, a, sr);
		sp            = fma(b, b, sp);
	}
	sr = simd_sum(sr);
	sp = simd_sum(sp);
	if (lane == 0u) {
		tg_ref[sg] = sr;
		tg_prj[sg] = sp;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		float vr = (lane < n_sg) ? tg_ref[lane] : 0.0f;
		float vp = (lane < n_sg) ? tg_prj[lane] : 0.0f;
		vr       = simd_sum(vr);
		vp       = simd_sum(vp);
		if (lane == 0u) {
			const float inv_d      = 1.0f / float(p.d);
			const float target_mag = sqrt(vr * inv_d);
			const float new_mag    = sqrt(max(vp * inv_d, 1e-5f));
			tg_ref[0]              = target_mag / new_mag;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float scale = tg_ref[0];
	if (p.accumulate != 0u) {
		for (uint i = tid; i < p.d; i += tg_size)
			dr[i] += pr[i] * scale;
	} else {
		for (uint i = tid; i < p.d; i += tg_size)
			dr[i] = pr[i] * scale;
	}
}

/*
 * modalities = tanh(routed); coefs[c * p + r] = sum_k predict_coef[(c * p + r) * p + k] * modalities[k];
 * pred[c] = hidden[c] + sum_r coefs[c * p + r] * hidden[r]; active_pred = pred[active_idx].
 */
kernel void altup_predict_mix_f32(device const float *hidden      [[buffer(0)]],
				  device const float *routed      [[buffer(1)]],
				  device const float *predict_coef [[buffer(2)]],
				  device float       *pred        [[buffer(3)]],
				  device float       *active_pred [[buffer(4)]],
				  constant AltUpPredictParams &p  [[buffer(5)]],
				  uint tgid                       [[threadgroup_position_in_grid]],
				  uint tid                        [[thread_index_in_threadgroup]],
				  uint tg_size                    [[threads_per_threadgroup]])
{
	if (tgid >= p.n_tokens)
		return;
	threadgroup float mod[GM3N_MAX_STREAMS];
	threadgroup float cf[GM3N_MAX_STREAMS * GM3N_MAX_STREAMS];

	const uint np = p.p;
	if (tid < np)
		mod[tid] = precise::tanh(routed[ulong(tgid) * np + tid]);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint cr = tid; cr < np * np; cr += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < np; k++)
			acc += predict_coef[ulong(cr) * np + k] * mod[k];
		cf[cr] = acc;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const ulong tok_base = ulong(tgid) * ulong(np) * ulong(p.d);
	device const float *h = hidden + tok_base;
	device float *o       = pred + tok_base;
	for (uint idx = tid; idx < np * p.d; idx += tg_size) {
		const uint c = idx / p.d;
		const uint i = idx - c * p.d;
		float acc    = h[idx];
		for (uint r = 0u; r < np; r++)
			acc += cf[c * np + r] * h[r * p.d + i];
		o[idx] = acc;
		if (c == p.active_idx)
			active_pred[ulong(tgid) * p.d + i] = acc;
	}
}

/*
 * coefs[s] = 1 + sum_k correct_coef[s * p + k] * tanh(routed[k]);
 * hidden[s] = pred[s] + coefs[s] * (activated - pred[active_idx]);
 * first_pred = hidden[active_idx] * (has_scale ? correct_scale : 1).
 */
kernel void altup_correct_mix_f32(device const float *pred         [[buffer(0)]],
				  device const float *activated    [[buffer(1)]],
				  device const float *routed       [[buffer(2)]],
				  device const float *correct_coef [[buffer(3)]],
				  device const float *correct_scale [[buffer(4)]],
				  device float       *hidden       [[buffer(5)]],
				  device float       *first_pred   [[buffer(6)]],
				  constant AltUpCorrectParams &p   [[buffer(7)]],
				  uint tgid                        [[threadgroup_position_in_grid]],
				  uint tid                         [[thread_index_in_threadgroup]],
				  uint tg_size                     [[threads_per_threadgroup]])
{
	if (tgid >= p.n_tokens)
		return;
	threadgroup float mod[GM3N_MAX_STREAMS];
	threadgroup float cf[GM3N_MAX_STREAMS];

	const uint np = p.p;
	if (tid < np)
		mod[tid] = precise::tanh(routed[ulong(tgid) * np + tid]);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (tid < np) {
		float acc = 1.0f;
		for (uint k = 0u; k < np; k++)
			acc += correct_coef[tid * np + k] * mod[k];
		cf[tid] = acc;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const ulong tok_base = ulong(tgid) * ulong(np) * ulong(p.d);
	device const float *pr  = pred + tok_base;
	device float *ho        = hidden + tok_base;
	device const float *act = activated + ulong(tgid) * ulong(p.d);
	device const float *pa  = pr + ulong(p.active_idx) * ulong(p.d);
	for (uint idx = tid; idx < np * p.d; idx += tg_size) {
		const uint s = idx / p.d;
		const uint i = idx - s * p.d;
		ho[idx]      = pr[idx] + cf[s] * (act[i] - pa[i]);
	}
	const float ca = cf[p.active_idx];
	for (uint i = tid; i < p.d; i += tg_size) {
		const float v = pa[i] + ca * (act[i] - pa[i]);
		first_pred[ulong(tgid) * p.d + i] =
			(p.has_scale != 0u) ? v * correct_scale[i] : v;
	}
}

/* hidden[t, s, i] += ple_out[t, i] for every inactive stream s = 1..p-1 (mask[t] == 0 skips token t). */
kernel void altup_ple_add_inactive_f32(device float       *hidden  [[buffer(0)]],
				       device const float *ple_out [[buffer(1)]],
				       constant uint      *mask    [[buffer(2)]],
				       constant AltUpPleAddParams &p [[buffer(3)]],
				       uint gid                    [[thread_position_in_grid]])
{
	const uint per_tok = (p.p - 1u) * p.d;
	const ulong total  = ulong(p.n_tokens) * ulong(per_tok);
	if (ulong(gid) >= total)
		return;
	const uint t = gid / per_tok;
	if (p.has_mask != 0u && mask[t] == 0u)
		return;
	const uint r = gid - t * per_tok;
	const uint s = 1u + r / p.d;
	const uint i = r - (s - 1u) * p.d;
	hidden[(ulong(t) * p.p + s) * p.d + i] += ple_out[ulong(t) * p.d + i];
}

/* out = ((active + attn) + laurel) * (1 / sqrt(2)); out may alias laurel. */
kernel void laurel_combine_f32(device const float *active_pred [[buffer(0)]],
			       device const float *attn        [[buffer(1)]],
			       device const float *laurel      [[buffer(2)]],
			       device float       *out         [[buffer(3)]],
			       constant LaurelCombineParams &p [[buffer(4)]],
			       uint gid                        [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	out[gid] = ((active_pred[gid] + attn[gid]) + laurel[gid]) * p.inv_sqrt_2;
}

/*
 * Gaussian Top-K activation sparsity + GeGLU over one row of d_ff gate values:
 * cutoff = mean + population_std * std_mul; out = gelu_tanh(max(gate - cutoff, 0)) * up.
 * One threadgroup per token; out may alias gate.
 */
kernel void gaussian_topk_geglu_tanh_f32(device const float *gate [[buffer(0)]],
					 device const float *up   [[buffer(1)]],
					 device float       *out  [[buffer(2)]],
					 constant GaussianTopkGegluParams &p [[buffer(3)]],
					 uint tgid                [[threadgroup_position_in_grid]],
					 uint tid                 [[thread_index_in_threadgroup]],
					 uint tg_size             [[threads_per_threadgroup]],
					 uint sg                  [[simdgroup_index_in_threadgroup]],
					 uint lane                [[thread_index_in_simdgroup]],
					 uint n_sg                [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_rows)
		return;
	const ulong base = ulong(tgid) * ulong(p.d_ff);
	device const float *g = gate + base;
	device const float *u = up + base;
	device float *o       = out + base;
	threadgroup float tg_red[32];
	threadgroup float tg_val[2];
	const float inv_n = 1.0f / float(p.d_ff);

	float s = 0.0f;
	for (uint i = tid; i < p.d_ff; i += tg_size)
		s += g[i];
	s = simd_sum(s);
	if (lane == 0u)
		tg_red[sg] = s;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		float v = (lane < n_sg) ? tg_red[lane] : 0.0f;
		v       = simd_sum(v);
		if (lane == 0u)
			tg_val[0] = v * inv_n;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float mean = tg_val[0];

	float var = 0.0f;
	for (uint i = tid; i < p.d_ff; i += tg_size) {
		const float dlt = g[i] - mean;
		var             = fma(dlt, dlt, var);
	}
	var = simd_sum(var);
	if (lane == 0u)
		tg_red[sg] = var;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		float v = (lane < n_sg) ? tg_red[lane] : 0.0f;
		v       = simd_sum(v);
		if (lane == 0u)
			tg_val[1] = mean + sqrt(v * inv_n) * p.std_mul;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float cutoff = tg_val[1];

	for (uint i = tid; i < p.d_ff; i += tg_size) {
		const float v = g[i] - cutoff;
		o[i]          = gelu_tanh_f32(max(v, 0.0f)) * u[i];
	}
}

#endif /* CINDER_ENGINE_GEMMA3N_OPS_METAL */
