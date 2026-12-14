/*
 * Cinder: engine/kernels/whisper_ops.metal
 *
 * Whisper encoder-decoder kernels for MetalWhisperBackend:
 *   whisper_conv1d_k3_gelu_f16   Conv1d (k=3, pad=1, stride=1|2) + bias + exact GELU
 *   whisper_transpose_add_pos_f32 [d_model, enc_frames] -> [enc_frames, d_model] + enc_pos_emb
 *   whisper_embed_tokens_f16     token embedding lookup (FP16) + decoder positional embedding (FP32)
 *   whisper_layernorm_f32        per-row LayerNorm (FP32 weight & bias)
 *   whisper_gemm_f16             tiled 32x32x32 simdgroup_float8x8 GEMM (FP16 weights, FP32 acc)
 *   whisper_gemv_f16             simd-reduced small-M GEMV/GEMM (FP16 weights, FP32 acc)
 *   whisper_mha_f32              online-softmax multi-head attention (bidirectional or causal)
 *
 * Included by metal_ops.metal after encoder_ops.metal / vision_ops.metal.
 * Re-uses nothing by redefining from metal_common.metal and uses no atomics.
 */
#ifndef CINDER_METAL_WHISPER_OPS_METAL
#define CINDER_METAL_WHISPER_OPS_METAL

constant uint WHISPER_GEMM_TILE = 32u;
constant uint WHISPER_NORM_TG   = 256u;
constant uint WHISPER_ATTN_TG   = 128u;
constant uint WHISPER_ATTN_MAX_HD = 256u;
constant uint WHISPER_ATTN_ACC  = WHISPER_ATTN_MAX_HD / WHISPER_ATTN_TG;

struct WhisperConv1dParams {
	uint in_ch;
	uint in_len;
	uint out_ch;
	uint out_len;
	uint stride;
	uint pad0;
	uint pad1;
	uint pad2;
};

struct WhisperTransposeAddPosParams {
	uint enc_frames;
	uint d_model;
	uint pad0;
	uint pad1;
};

struct WhisperEmbedParams {
	uint n_tokens;
	uint d_model;
	uint start_pos;
	uint pad0;
};

struct WhisperLayerNormParams {
	uint  rows;
	uint  dim;
	uint  x_elem_offset;
	float eps;
	uint  pad0;
	uint  pad1;
	uint  pad2;
	uint  pad3;
};

struct WhisperGemmParams {
	uint M;
	uint N;
	uint K;
	uint has_bias;
	uint add_residual;
	uint apply_gelu;
	uint a_elem_offset;
	uint pad0;
};

struct WhisperMhaParams {
	uint  q_len;
	uint  kv_len;
	uint  n_heads;
	uint  head_dim;
	uint  causal;
	uint  causal_q_offset;
	float scale;
	uint  pad0;
};

/* erf(x), Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7). */
inline float whisper_erf_f32(float x)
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

inline float whisper_gelu_exact_f32(float x)
{
	return 0.5f * x * (1.0f + whisper_erf_f32(x * 0.70710678118654752440f));
}

inline float whisper_tg_sum(float v, threadgroup float *red, uint sg, uint lane, uint n_sg)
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

inline float whisper_tg_max(float v, threadgroup float *red, uint sg, uint lane, uint n_sg)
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
/* Conv1d (k=3, pad=1, stride=1|2) + bias + exact GELU                        */
/*   in: [in_ch, in_len] FP32; w: [out_ch, in_ch, 3] FP16; b: [out_ch] FP32   */
/*   Grid: (out_len, out_ch, 1)                                               */
/* -------------------------------------------------------------------------- */

kernel void whisper_conv1d_k3_gelu_f16(device const float           *in  [[buffer(0)]],
				       device const half            *w   [[buffer(1)]],
				       device const float           *b   [[buffer(2)]],
				       device float                 *out [[buffer(3)]],
				       constant WhisperConv1dParams &p   [[buffer(4)]],
				       uint2 gid                         [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint o = gid.y;
	if (t >= p.out_len || o >= p.out_ch)
		return;

	const int base_t = int(t) * int(p.stride) - 1;
	float acc = b[o];
	for (uint ic = 0u; ic < p.in_ch; ic++) {
		device const float *xin = in + ulong(ic) * ulong(p.in_len);
		device const half  *wic = w + (ulong(o) * ulong(p.in_ch) + ulong(ic)) * 3ul;
		if (base_t >= 0 && base_t < int(p.in_len))
			acc = fma(xin[base_t], float(wic[0]), acc);
		const int t1 = base_t + 1;
		if (t1 >= 0 && t1 < int(p.in_len))
			acc = fma(xin[t1], float(wic[1]), acc);
		const int t2 = base_t + 2;
		if (t2 >= 0 && t2 < int(p.in_len))
			acc = fma(xin[t2], float(wic[2]), acc);
	}
	out[ulong(o) * ulong(p.out_len) + ulong(t)] = whisper_gelu_exact_f32(acc);
}

/* [d_model, enc_frames] -> [enc_frames, d_model] + enc_pos_emb */
kernel void whisper_transpose_add_pos_f32(device const float                    *c2  [[buffer(0)]],
					  device const float                    *pos [[buffer(1)]],
					  device float                          *out [[buffer(2)]],
					  constant WhisperTransposeAddPosParams &p   [[buffer(3)]],
					  uint gid                                   [[thread_position_in_grid]])
{
	const ulong total = ulong(p.enc_frames) * ulong(p.d_model);
	if (ulong(gid) >= total)
		return;
	const uint t = gid / p.d_model;
	const uint c = gid % p.d_model;
	out[gid] = c2[ulong(c) * ulong(p.enc_frames) + ulong(t)] + pos[gid];
}

/* h[t, c] = float(tok_emb[token_ids[t], c]) + pos_emb[start_pos + t, c] */
kernel void whisper_embed_tokens_f16(device const int             *token_ids [[buffer(0)]],
				     device const half            *tok_emb   [[buffer(1)]],
				     device const float           *pos_emb   [[buffer(2)]],
				     device float                 *out       [[buffer(3)]],
				     constant WhisperEmbedParams  &p         [[buffer(4)]],
				     uint gid                                [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_tokens) * ulong(p.d_model);
	if (ulong(gid) >= total)
		return;
	const uint t   = gid / p.d_model;
	const uint c   = gid % p.d_model;
	const uint tid = uint(token_ids[t]);
	out[gid] = float(tok_emb[ulong(tid) * ulong(p.d_model) + ulong(c)]) +
		   pos_emb[ulong(p.start_pos + t) * ulong(p.d_model) + ulong(c)];
}

/* -------------------------------------------------------------------------- */
/* LayerNorm: one 256-thread threadgroup per row (in-place safe)              */
/* -------------------------------------------------------------------------- */

kernel void whisper_layernorm_f32(device const float              *x   [[buffer(0)]],
				  device const float              *w   [[buffer(1)]],
				  device const float              *b   [[buffer(2)]],
				  device float                    *out [[buffer(3)]],
				  constant WhisperLayerNormParams &p   [[buffer(4)]],
				  uint row                             [[threadgroup_position_in_grid]],
				  uint tid                             [[thread_index_in_threadgroup]],
				  uint sg                              [[simdgroup_index_in_threadgroup]],
				  uint lane                            [[thread_index_in_simdgroup]],
				  uint n_sg                            [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (row >= p.rows)
		return;

	device const float *xi = x + ulong(p.x_elem_offset) + ulong(row) * ulong(p.dim);
	device float       *yo = out + ulong(row) * ulong(p.dim);

	float s = 0.0f;
	for (uint i = tid; i < p.dim; i += WHISPER_NORM_TG)
		s += xi[i];
	const float mean = whisper_tg_sum(s, red, sg, lane, n_sg) / float(p.dim);

	float v = 0.0f;
	for (uint i = tid; i < p.dim; i += WHISPER_NORM_TG) {
		const float d = xi[i] - mean;
		v = fma(d, d, v);
	}
	const float var = whisper_tg_sum(v, red, sg, lane, n_sg) / float(p.dim);
	const float inv = rsqrt(var + p.eps);

	for (uint i = tid; i < p.dim; i += WHISPER_NORM_TG)
		yo[i] = fma((xi[i] - mean) * inv, w[i], b[i]);
}

/* -------------------------------------------------------------------------- */
/* GEMM (32x32x32 simdgroup_float8x8) & small-M GEMV                          */
/* -------------------------------------------------------------------------- */

kernel void whisper_gemm_f16(device const float        *A    [[buffer(0)]],
			     device const half         *B    [[buffer(1)]],
			     device const float        *bias [[buffer(2)]],
			     device float              *C    [[buffer(3)]],
			     constant WhisperGemmParams &p   [[buffer(4)]],
			     uint2 tg                        [[threadgroup_position_in_grid]],
			     uint  tid                       [[thread_index_in_threadgroup]],
			     uint  sg                        [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_A[WHISPER_GEMM_TILE * WHISPER_GEMM_TILE];
	threadgroup float sh_B[WHISPER_GEMM_TILE * WHISPER_GEMM_TILE];
	threadgroup float sh_C[WHISPER_GEMM_TILE * WHISPER_GEMM_TILE];

	const uint m0   = tg.y * WHISPER_GEMM_TILE;
	const uint n0   = tg.x * WHISPER_GEMM_TILE;
	const uint sg_m = sg >> 1;
	const uint sg_n = sg & 1u;

	simdgroup_float8x8 acc[2][2];
	for (uint i = 0u; i < 2u; i++)
		for (uint j = 0u; j < 2u; j++)
			acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

	device const float *A_base = A + ulong(p.a_elem_offset);
	for (uint k0 = 0u; k0 < p.K; k0 += WHISPER_GEMM_TILE) {
		for (uint e = tid; e < WHISPER_GEMM_TILE * WHISPER_GEMM_TILE; e += 128u) {
			const uint rl = e >> 5;
			const uint kl = e & 31u;
			const uint gk = k0 + kl;
			const uint gm = m0 + rl;
			const uint gn = n0 + rl;
			sh_A[rl * WHISPER_GEMM_TILE + kl] =
				(gm < p.M && gk < p.K) ? A_base[ulong(gm) * ulong(p.K) + ulong(gk)] : 0.0f;
			sh_B[kl * WHISPER_GEMM_TILE + rl] =
				(gn < p.N && gk < p.K) ? float(B[ulong(gn) * ulong(p.K) + ulong(gk)]) : 0.0f;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		for (uint kk = 0u; kk < WHISPER_GEMM_TILE / 8u; kk++) {
			simdgroup_float8x8 a[2];
			simdgroup_float8x8 b[2];
			for (uint i = 0u; i < 2u; i++)
				simdgroup_load(a[i], sh_A + (sg_m * 16u + i * 8u) * WHISPER_GEMM_TILE + kk * 8u,
					       WHISPER_GEMM_TILE);
			for (uint j = 0u; j < 2u; j++)
				simdgroup_load(b[j], sh_B + (kk * 8u) * WHISPER_GEMM_TILE + sg_n * 16u + j * 8u,
					       WHISPER_GEMM_TILE);
			for (uint i = 0u; i < 2u; i++)
				for (uint j = 0u; j < 2u; j++)
					simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	for (uint i = 0u; i < 2u; i++)
		for (uint j = 0u; j < 2u; j++)
			simdgroup_store(acc[i][j],
					sh_C + (sg_m * 16u + i * 8u) * WHISPER_GEMM_TILE + sg_n * 16u + j * 8u,
					WHISPER_GEMM_TILE);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint e = tid; e < WHISPER_GEMM_TILE * WHISPER_GEMM_TILE; e += 128u) {
		const uint ml = e >> 5;
		const uint nl = e & 31u;
		const uint gm = m0 + ml;
		const uint gn = n0 + nl;
		if (gm < p.M && gn < p.N) {
			float v = sh_C[e];
			if (p.has_bias != 0u)
				v += bias[gn];
			if (p.apply_gelu != 0u)
				v = whisper_gelu_exact_f32(v);
			device float *dst = C + ulong(gm) * ulong(p.N) + ulong(gn);
			*dst = (p.add_residual != 0u) ? (*dst + v) : v;
		}
	}
}

/* Grid: (ceil(N / 4), M, 1) threadgroups of 128 threads (4 simdgroups). */
kernel void whisper_gemv_f16(device const float        *A    [[buffer(0)]],
			     device const half         *B    [[buffer(1)]],
			     device const float        *bias [[buffer(2)]],
			     device float              *C    [[buffer(3)]],
			     constant WhisperGemmParams &p   [[buffer(4)]],
			     uint2 tg                        [[threadgroup_position_in_grid]],
			     uint  sg                        [[simdgroup_index_in_threadgroup]],
			     uint  lane                      [[thread_index_in_simdgroup]])
{
	const uint n = tg.x * 4u + sg;
	const uint m = tg.y;
	if (n >= p.N || m >= p.M)
		return;

	device const float *A_row = A + ulong(p.a_elem_offset) + ulong(m) * ulong(p.K);
	device const half  *B_row = B + ulong(n) * ulong(p.K);

	float acc = 0.0f;
	if ((p.K & 3u) == 0u && (p.a_elem_offset & 3u) == 0u) {
		const uint k4 = p.K >> 2;
		device const float4 *A4 = (device const float4 *)A_row;
		device const half4  *B4 = (device const half4 *)B_row;
		for (uint k = lane; k < k4; k += 32u) {
			const float4 a = A4[k];
			const float4 b = float4(B4[k]);
			acc = fma(a.x, b.x, acc);
			acc = fma(a.y, b.y, acc);
			acc = fma(a.z, b.z, acc);
			acc = fma(a.w, b.w, acc);
		}
	} else {
		for (uint k = lane; k < p.K; k += 32u)
			acc = fma(A_row[k], float(B_row[k]), acc);
	}

	acc = simd_sum(acc);
	if (lane == 0u) {
		if (p.has_bias != 0u)
			acc += bias[n];
		if (p.apply_gelu != 0u)
			acc = whisper_gelu_exact_f32(acc);
		device float *dst = C + ulong(m) * ulong(p.N) + ulong(n);
		*dst = (p.add_residual != 0u) ? (*dst + acc) : acc;
	}
}

/* -------------------------------------------------------------------------- */
/* Multi-head attention (bidirectional or causal) with online softmax         */
/*   Grid: (n_heads, q_len, 1) threadgroups of 128 threads                    */
/* -------------------------------------------------------------------------- */

kernel void whisper_mha_f32(device const float       *q   [[buffer(0)]],
			    device const float       *k   [[buffer(1)]],
			    device const float       *v   [[buffer(2)]],
			    device float             *out [[buffer(3)]],
			    constant WhisperMhaParams &p  [[buffer(4)]],
			    uint2 tgid                    [[threadgroup_position_in_grid]],
			    uint  tid                     [[thread_index_in_threadgroup]],
			    uint  sg                      [[simdgroup_index_in_threadgroup]],
			    uint  lane                    [[thread_index_in_simdgroup]],
			    uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint head = tgid.x;
	const uint qrow = tgid.y;
	if (head >= p.n_heads || qrow >= p.q_len)
		return;

	const uint  D      = p.head_dim;
	const ulong stride = ulong(p.n_heads) * ulong(D);
	const uint  limit  = (p.causal != 0u) ? min(p.kv_len, p.causal_q_offset + qrow + 1u) : p.kv_len;

	threadgroup float q_sh[WHISPER_ATTN_MAX_HD];
	threadgroup float p_sh[WHISPER_ATTN_TG];
	threadgroup float red[32];

	device const float *qh = q + ulong(qrow) * stride + ulong(head) * ulong(D);
	for (uint i = tid; i < D; i += WHISPER_ATTN_TG)
		q_sh[i] = qh[i];

	float acc[WHISPER_ATTN_ACC];
	for (uint a = 0u; a < WHISPER_ATTN_ACC; a++)
		acc[a] = 0.0f;
	float run_max = -1.0e30f;
	float run_sum = 0.0f;

	for (uint t0 = 0u; t0 < limit; t0 += WHISPER_ATTN_TG) {
		threadgroup_barrier(mem_flags::mem_threadgroup);

		float s = -1.0e30f;
		const uint kt = t0 + tid;
		if (kt < limit) {
			device const float *kr = k + ulong(kt) * stride + ulong(head) * ulong(D);
			float dot = 0.0f;
			for (uint i = 0u; i < D; i++)
				dot = fma(q_sh[i], kr[i], dot);
			s = dot * p.scale;
		}

		const float tile_max = whisper_tg_max(s, red, sg, lane, n_sg);
		const float new_max  = max(run_max, tile_max);
		const float corr     = precise::exp(run_max - new_max);
		const float pj       = (kt < limit) ? precise::exp(s - new_max) : 0.0f;
		p_sh[tid] = pj;
		const float tile_sum = whisper_tg_sum(pj, red, sg, lane, n_sg);
		run_sum = run_sum * corr + tile_sum;
		run_max = new_max;

		const uint n_valid = min(WHISPER_ATTN_TG, limit - t0);
		for (uint a = 0u; a < WHISPER_ATTN_ACC; a++) {
			const uint d = tid + a * WHISPER_ATTN_TG;
			if (d >= D)
				continue;
			float o = acc[a] * corr;
			for (uint j = 0u; j < n_valid; j++)
				o = fma(p_sh[j], v[ulong(t0 + j) * stride + ulong(head) * ulong(D) + d], o);
			acc[a] = o;
		}
	}

	const float inv = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
	device float *oh = out + ulong(qrow) * stride + ulong(head) * ulong(D);
	for (uint a = 0u; a < WHISPER_ATTN_ACC; a++) {
		const uint d = tid + a * WHISPER_ATTN_TG;
		if (d < D)
			oh[d] = acc[a] * inv;
	}
}

#endif /* CINDER_METAL_WHISPER_OPS_METAL */
