/*
 * Cinder: engine/kernels/encoder_ops.metal
 *
 * Bidirectional-encoder kernels for Metal 3.1 / 4 (BERT, XLM-RoBERTa / BGE-M3, ModernBERT,
 * bidirectional EmbeddingGemma). Every kernel is the FP32 twin of the CpuRefBackend encoder path;
 * every matrix multiplication of the model runs through the format-owning quant registry, so
 * nothing here knows how a checkpoint stores its weights.
 *
 *   layernorm_rows_f32       per-row LayerNorm (two-pass mean / variance), weight and optional bias; may run in place
 *   add_bias_rows_f32        x[r][c] += bias[c], in place
 *   gelu_rows_f32            exact (erf) or tanh-approximation GELU, in place
 *   geglu_mul_rows_f32       act(gate) * up over split [gate, up] buffers or a fused [gate | up] row
 *   add_pos_type_embed_f32   h = h * embed_scale + position row + token-type row (the embedding lookup runs first)
 *   bidir_gqa_attention_f32  one threadgroup per (query row, head): online-softmax attention over
 *                            [k_start, k_end] with an optional symmetric sliding window and GQA head mapping
 *
 * Must be #included by metal_ops.metal after glm5_ops.metal. Everything new is prefixed enc_ / ENC_ or
 * carries the _f32 encoder kernel names above (ADR 0002 Invariant 6).
 */
#ifndef CINDER_ENGINE_ENCODER_OPS_METAL
#define CINDER_ENGINE_ENCODER_OPS_METAL

constant uint ENC_BIDIR_TG     = 128u; /* threads per attention threadgroup; also the key tile width */
constant uint ENC_BIDIR_MAX_HD = 512u; /* head_dim upper bound (4 accumulator elements per thread) */
constant uint ENC_BIDIR_ACC    = ENC_BIDIR_MAX_HD / ENC_BIDIR_TG;

/* -------------------------------------------------------------------------- */
/* Helpers                                                                      */
/* -------------------------------------------------------------------------- */

/*
 * erf(x), Abramowitz & Stegun 7.1.26 evaluated in FP32: |error| <= 1.5e-7 over the real line, i.e. well
 * inside 1e-6 of std::erff. MSL has no erf in its math library.
 */
inline float enc_erf_f32(float x)
{
	const float ax = fabs(x);
	const float t  = 1.0f / fma(0.3275911f, ax, 1.0f);
	float poly = 1.061405429f;
	poly = fma(poly, t, -1.453152027f);
	poly = fma(poly, t, 1.421413741f);
	poly = fma(poly, t, -0.284496736f);
	poly = fma(poly, t, 0.254829592f);
	poly *= t;
	const float y = 1.0f - poly * precise::exp(-ax * ax);
	return (x < 0.0f) ? -y : y;
}

inline float enc_gelu_exact_f32(float x)
{
	return 0.5f * x * (1.0f + enc_erf_f32(x * 0.70710678118654752440f));
}

inline float enc_gelu_tanh_f32(float x)
{
	const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
	return 0.5f * x * (1.0f + precise::tanh(inner));
}

inline float enc_act_f32(float x, uint mode)
{
	if (mode == 2u)
		return silu_f32(x);
	return (mode == 0u) ? enc_gelu_exact_f32(x) : enc_gelu_tanh_f32(x);
}

/* Sum of one value per thread over the whole threadgroup; every thread receives the same result. */
inline float enc_tg_sum(float v, threadgroup float *red, uint sg, uint lane, uint n_sg)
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

/* Maximum of one value per thread over the whole threadgroup; every thread receives the same result. */
inline float enc_tg_max(float v, threadgroup float *red, uint sg, uint lane, uint n_sg)
{
	v = simd_max(v);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (lane == 0u)
		red[sg] = v;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float m = red[0];
	for (uint i = 1u; i < n_sg; i++)
		m = max(m, red[i]);
	return m;
}

/* -------------------------------------------------------------------------- */
/* LayerNorm / GELU / GeGLU                                                     */
/* Grid: layernorm (n_rows) threadgroups of <= 256 threads; the rest are 1-D.   */
/* -------------------------------------------------------------------------- */

kernel void layernorm_rows_f32(device const float           *x    [[buffer(0)]],
			       device const float           *w    [[buffer(1)]],
			       device const float           *b    [[buffer(2)]],
			       device float                 *out  [[buffer(3)]],
			       constant MetalLayerNormParams &p   [[buffer(4)]],
			       uint tgid                          [[threadgroup_position_in_grid]],
			       uint tid                           [[thread_index_in_threadgroup]],
			       uint tg_size                       [[threads_per_threadgroup]],
			       uint sg                            [[simdgroup_index_in_threadgroup]],
			       uint lane                          [[thread_index_in_simdgroup]],
			       uint n_sg                          [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_rows)
		return;

	threadgroup float red[32];
	device const float *xr = x + ulong(tgid) * ulong(p.dim);
	device float *yr       = out + ulong(tgid) * ulong(p.dim);
	const float inv_n      = 1.0f / float(p.dim);

	float s = 0.0f;
	for (uint i = tid; i < p.dim; i += tg_size)
		s += xr[i];
	const float mean = enc_tg_sum(s, red, sg, lane, n_sg) * inv_n;

	float v = 0.0f;
	for (uint i = tid; i < p.dim; i += tg_size) {
		const float dlt = xr[i] - mean;
		v = fma(dlt, dlt, v);
	}
	const float rstd = rsqrt(enc_tg_sum(v, red, sg, lane, n_sg) * inv_n + p.eps);

	/* The barriers inside enc_tg_sum order every read of xr before any write below, so out may alias x. */
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint i = tid; i < p.dim; i += tg_size) {
		float y = (xr[i] - mean) * rstd * w[i];
		if (p.has_bias != 0u)
			y += b[i];
		yr[i] = y;
	}
}

/* In-place per-head no-bias LayerNorm with per-head [n_heads, head_dim] weight (Cohere Command-R+). */
kernel void layernorm_heads_2d_f32(device float                        *x    [[buffer(0)]],
				   device const float                  *w    [[buffer(1)]],
				   constant MetalLayerNormHeads2DParams &p   [[buffer(2)]],
				   uint tgid                                 [[threadgroup_position_in_grid]],
				   uint tid                                  [[thread_index_in_threadgroup]],
				   uint tg_size                              [[threads_per_threadgroup]],
				   uint sg                                   [[simdgroup_index_in_threadgroup]],
				   uint lane                                 [[thread_index_in_simdgroup]],
				   uint n_sg                                 [[simdgroups_per_threadgroup]])
{
	const uint total_rows = p.n_tokens * p.n_heads;
	if (tgid >= total_rows)
		return;

	const uint h = tgid % p.n_heads;
	threadgroup float red[32];
	device float       *xr = x + ulong(tgid) * ulong(p.head_dim);
	device const float *wh = w + ulong(h) * ulong(p.head_dim);
	const float inv_n      = 1.0f / float(p.head_dim);

	float s = 0.0f;
	for (uint i = tid; i < p.head_dim; i += tg_size)
		s += xr[i];
	const float mean = enc_tg_sum(s, red, sg, lane, n_sg) * inv_n;

	float v = 0.0f;
	for (uint i = tid; i < p.head_dim; i += tg_size) {
		const float dlt = xr[i] - mean;
		v = fma(dlt, dlt, v);
	}
	const float rstd = rsqrt(enc_tg_sum(v, red, sg, lane, n_sg) * inv_n + p.eps);

	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint i = tid; i < p.head_dim; i += tg_size)
		xr[i] = (xr[i] - mean) * rstd * wh[i];
}

kernel void gelu_rows_f32(device float                 *x   [[buffer(0)]],
			  constant MetalGeluParams     &p   [[buffer(1)]],
			  uint gid                           [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	x[gid] = enc_act_f32(x[gid], p.mode);
}

/*
 * act(gate) * up. p.fused == 0: gate and up are separate [n_rows, d_ff] buffers. p.fused == 1: gate is the
 * [n_rows, 2 * d_ff] output of the fused gate_up projection (gate half first) and up is ignored.
 */
kernel void geglu_mul_rows_f32(device const float         *gate [[buffer(0)]],
			       device const float         *up   [[buffer(1)]],
			       device float               *out  [[buffer(2)]],
			       constant MetalGeGluParams  &p    [[buffer(3)]],
			       uint gid                         [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_rows) * ulong(p.d_ff);
	if (ulong(gid) >= total)
		return;
	const ulong row = ulong(gid) / ulong(p.d_ff);
	const ulong col = ulong(gid) - row * ulong(p.d_ff);
	float g, u;
	if (p.fused != 0u) {
		const ulong base = row * 2ul * ulong(p.d_ff);
		g = gate[base + col];
		u = gate[base + ulong(p.d_ff) + col];
	} else {
		g = gate[gid];
		u = up[gid];
	}
	out[gid] = enc_act_f32(g, p.mode) * u;
}

/* -------------------------------------------------------------------------- */
/* Embedding position / token-type add                                          */
/* -------------------------------------------------------------------------- */

kernel void add_pos_type_embed_f32(device float                      *h        [[buffer(0)]],
				   device const float                *pos_embd [[buffer(1)]],
				   device const float                *typ_embd [[buffer(2)]],
				   device const int                  *type_ids [[buffer(3)]],
				   constant MetalPosTypeEmbedParams  &p        [[buffer(4)]],
				   uint gid                                    [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_tokens) * ulong(p.d_model);
	if (ulong(gid) >= total)
		return;
	const ulong t = ulong(gid) / ulong(p.d_model);
	const ulong i = ulong(gid) - t * ulong(p.d_model);
	float v = h[gid] * p.embed_scale;
	if (p.has_pos != 0u)
		v += pos_embd[(ulong(p.pos_offset) + t) * ulong(p.d_model) + i];
	if (p.has_type != 0u)
		v += typ_embd[ulong(uint(type_ids[t])) * ulong(p.d_model) + i];
	h[gid] = v;
}

/* -------------------------------------------------------------------------- */
/* Bidirectional GQA attention                                                  */
/*                                                                              */
/* q [n_tokens, n_heads * D], k / v [n_tokens, n_kv_heads * D] -> out like q.   */
/* Grid: (n_heads, n_tokens) threadgroups of ENC_BIDIR_TG threads. The keys     */
/* [k_start, k_end] are consumed in tiles of ENC_BIDIR_TG with a running         */
/* (max, sum, accumulator) online softmax, all in FP32.                         */
/* -------------------------------------------------------------------------- */

kernel void bidir_gqa_attention_f32(device const float           *q    [[buffer(0)]],
				    device const float           *k    [[buffer(1)]],
				    device const float           *v    [[buffer(2)]],
				    device float                 *out  [[buffer(3)]],
				    constant MetalBidirAttnParams &p   [[buffer(4)]],
				    uint2 tgid                         [[threadgroup_position_in_grid]],
				    uint tid                           [[thread_index_in_threadgroup]],
				    uint sg                            [[simdgroup_index_in_threadgroup]],
				    uint lane                          [[thread_index_in_simdgroup]],
				    uint n_sg                          [[simdgroups_per_threadgroup]])
{
	const uint head = tgid.x;
	const uint qrow = tgid.y;
	if (head >= p.n_heads || qrow >= p.n_tokens)
		return;

	const uint  D     = p.head_dim;
	const uint  kvh   = head / (p.n_heads / p.n_kv_heads);
	const ulong q_stride  = ulong(p.n_heads) * ulong(D);
	const ulong kv_stride = ulong(p.n_kv_heads) * ulong(D);

	const uint k_start = (p.swa_radius != 0u && qrow > p.swa_radius) ? (qrow - p.swa_radius) : 0u;
	const uint k_end   = (p.swa_radius != 0u) ? min(p.n_tokens - 1u, qrow + p.swa_radius) : (p.n_tokens - 1u);

	threadgroup float q_sh[ENC_BIDIR_MAX_HD];
	threadgroup float p_sh[ENC_BIDIR_TG];
	threadgroup float red[32];

	device const float *qh = q + ulong(qrow) * q_stride + ulong(head) * ulong(D);
	for (uint i = tid; i < D; i += ENC_BIDIR_TG)
		q_sh[i] = qh[i];

	float acc[ENC_BIDIR_ACC];
	for (uint a = 0u; a < ENC_BIDIR_ACC; a++)
		acc[a] = 0.0f;
	float run_max = -1.0e30f;
	float run_sum = 0.0f;

	for (uint t0 = k_start; t0 <= k_end; t0 += ENC_BIDIR_TG) {
		threadgroup_barrier(mem_flags::mem_threadgroup);

		float s = -1.0e30f;
		const uint kt = t0 + tid;
		if (kt <= k_end) {
			device const float *kr = k + ulong(kt) * kv_stride + ulong(kvh) * ulong(D);
			float dot = 0.0f;
			for (uint i = 0u; i < D; i++)
				dot = fma(q_sh[i], kr[i], dot);
			s = dot * p.scale;
		}

		const float tile_max = enc_tg_max(s, red, sg, lane, n_sg);
		const float new_max  = max(run_max, tile_max);
		const float corr     = precise::exp(run_max - new_max);
		const float pj       = (kt <= k_end) ? precise::exp(s - new_max) : 0.0f;
		p_sh[tid] = pj;
		const float tile_sum = enc_tg_sum(pj, red, sg, lane, n_sg);
		run_sum = run_sum * corr + tile_sum;
		run_max = new_max;

		const uint n_valid = min(ENC_BIDIR_TG, k_end - t0 + 1u);
		for (uint a = 0u; a < ENC_BIDIR_ACC; a++) {
			const uint d = tid + a * ENC_BIDIR_TG;
			if (d >= D)
				continue;
			float o = acc[a] * corr;
			for (uint j = 0u; j < n_valid; j++)
				o = fma(p_sh[j], v[ulong(t0 + j) * kv_stride + ulong(kvh) * ulong(D) + d], o);
			acc[a] = o;
		}
	}

	const float inv = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
	device float *oh = out + ulong(qrow) * q_stride + ulong(head) * ulong(D);
	for (uint a = 0u; a < ENC_BIDIR_ACC; a++) {
		const uint d = tid + a * ENC_BIDIR_TG;
		if (d < D)
			oh[d] = acc[a] * inv;
	}
}

#endif /* CINDER_ENGINE_ENCODER_OPS_METAL */
