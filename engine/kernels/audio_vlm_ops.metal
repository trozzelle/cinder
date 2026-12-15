/*
 * Cinder: engine/kernels/audio_vlm_ops.metal
 *
 * Apple Silicon Metal 4 / MSL compute kernels for Audio-in-VLM encoders:
 *   - Google Gemma 4 USM AudioConformer (Conv2d + RMSNorm + ReLU stem,
 *     chunked local relative self-attention with logit softcap, causal
 *     depthwise Conv1d + GLU, Macaron FFN with clipped FP16 linears)
 *   - Qwen2.5-Omni Audio Tower (Conv1d + exact GELU, sinusoidal pos,
 *     bidirectional MHA, LayerNorm, AvgPool1d k=2, 2-layer GELU projector)
 *
 * Included by engine/kernels/metal_ops.metal; reuses silu_f32 / sigmoid_f32
 * from metal_common.metal.
 */
#ifndef CINDER_ENGINE_AUDIO_VLM_OPS_METAL
#define CINDER_ENGINE_AUDIO_VLM_OPS_METAL

constant uint AVLM_ATTN_MAX_HD = 256u;
constant uint AVLM_ATTN_DPL = AVLM_ATTN_MAX_HD / 32u; /* 8 elems/lane */
constant uint AVLM_ATTN_SGS = 4u;

struct AudioVlmConv2dParams {
	uint in_ch;
	uint in_h;
	uint in_w;
	uint out_ch;
	uint out_h;
	uint out_w;
	uint kh;
	uint kw;
	uint stride;
	uint pad;
	uint has_bias;
	float eps;
};

struct AudioVlmFlattenParams {
	uint C;
	uint H_in;
	uint T_out;
	uint F;
};

struct AudioVlmNormParams {
	uint rows;
	uint dim;
	float eps;
	float res_scale;
	uint flags;
	uint pad0;
	uint pad1;
	uint pad2;
};

struct AudioVlmGemmParams {
	uint M;
	uint N;
	uint K;
	uint flags; /* bit0:bias, bit1:clip, bit2:add_res, bits3..4:act(0=none,1=silu,2=gelu) */
	float imin;
	float imax;
	float omin;
	float omax;
};

struct AudioVlmRelAttnParams {
	uint T;
	uint n_heads;
	uint head_dim;
	uint n_rel;
	uint chunk;
	uint c_left;
	uint c_right;
	int max_right;
	float logit_cap;
	uint pad0;
	uint pad1;
	uint pad2;
};

struct AudioVlmGluParams {
	uint T;
	uint H;
	uint pad0;
	uint pad1;
};

struct AudioVlmDwConvParams {
	uint T;
	uint H;
	uint K;
	uint pad0;
};

struct AudioVlmOmniConvParams {
	uint in_ch;
	uint in_len;
	uint out_ch;
	uint out_len;
	uint stride;
	uint flags; /* bit0:bias, bit1:transpose_out, bit2:add_pos */
	uint pad0;
	uint pad1;
};

struct AudioVlmFullMhaParams {
	uint T;
	uint n_heads;
	uint head_dim;
	float scale;
};

struct AudioVlmPoolParams {
	uint T2;
	uint T3;
	uint H;
	uint pad0;
};

/* Abramowitz & Stegun 7.1.26 erf(x) (|error| <= 1.5e-7). */
inline float audio_vlm_erf_f32(float x)
{
	const float sign = (x < 0.0f) ? -1.0f : 1.0f;
	const float ax = fabs(x);
	const float t = 1.0f / (1.0f + 0.3275911f * ax);
	const float poly =
		((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t +
		 0.254829592f) *
		t;
	return sign * (1.0f - poly * exp(-ax * ax));
}

inline float audio_vlm_gelu_exact_f32(float x)
{
	return 0.5f * x * (1.0f + audio_vlm_erf_f32(x * 0.70710678118654752440f));
}

/* 1. Conv2d [in_ch, in_h, in_w] -> [out_ch, out_h, out_w] + per-(oh, ow) channel RMSNorm + ReLU */
kernel void audio_vlm_conv2d_rmsnorm_relu_f32(device const float *in_chw [[buffer(0)]],
                                              device const float *weight [[buffer(1)]],
                                              device const float *bias [[buffer(2)]],
                                              device const float *norm_w [[buffer(3)]],
                                              device float *out_chw [[buffer(4)]],
                                              constant AudioVlmConv2dParams &p [[buffer(5)]],
                                              uint tg_idx [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint tg_size [[threads_per_threadgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint n_sg [[simdgroups_per_threadgroup]])
{
	const uint total_pos = p.out_h * p.out_w;
	if (tg_idx >= total_pos)
		return;
	const uint oh = tg_idx / p.out_w;
	const uint ow = tg_idx - oh * p.out_w;

	threadgroup float tg_sum[32];
	float ss = 0.0f;
	const ulong hw_in = ulong(p.in_h) * ulong(p.in_w);
	const ulong hw_out = ulong(p.out_h) * ulong(p.out_w);
	const ulong kw_kh = ulong(p.kh) * ulong(p.kw);

	for (uint o = tid; o < p.out_ch; o += tg_size) {
		float acc = (p.has_bias != 0u) ? bias[o] : 0.0f;
		for (uint ic = 0u; ic < p.in_ch; ++ic) {
			device const float *xin = in_chw + ulong(ic) * hw_in;
			device const float *wk =
				weight + (ulong(o) * ulong(p.in_ch) + ulong(ic)) * kw_kh;
			for (uint kh = 0u; kh < p.kh; ++kh) {
				const int ih = int(oh * p.stride + kh) - int(p.pad);
				if (ih < 0 || ih >= int(p.in_h))
					continue;
				for (uint kw = 0u; kw < p.kw; ++kw) {
					const int iw = int(ow * p.stride + kw) - int(p.pad);
					if (iw < 0 || iw >= int(p.in_w))
						continue;
					acc = fma(xin[ulong(ih) * ulong(p.in_w) + ulong(iw)],
					          wk[ulong(kh) * ulong(p.kw) + ulong(kw)], acc);
				}
			}
		}
		out_chw[ulong(o) * hw_out + ulong(tg_idx)] = acc;
		ss = fma(acc, acc, ss);
	}

	ss = simd_sum(ss);
	if (lane == 0u)
		tg_sum[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		float val = (lane < n_sg) ? tg_sum[lane] : 0.0f;
		val = simd_sum(val);
		if (lane == 0u)
			tg_sum[0] = rsqrt(val / float(p.out_ch) + p.eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float inv = tg_sum[0];

	for (uint o = tid; o < p.out_ch; o += tg_size) {
		const ulong idx = ulong(o) * hw_out + ulong(tg_idx);
		const float nv = out_chw[idx] * inv * norm_w[o];
		out_chw[idx] = (nv > 0.0f) ? nv : 0.0f;
	}
}

/* 2. Flatten [C, H_in, F] -> [T_out, F * C] */
kernel void audio_vlm_flatten_chw_to_tfc_f32(device const float *in_chw [[buffer(0)]],
                                             device float *out_tfc [[buffer(1)]],
                                             constant AudioVlmFlattenParams &p [[buffer(2)]],
                                             uint gid [[thread_position_in_grid]])
{
	const uint flat_dim = p.F * p.C;
	const uint total = p.T_out * flat_dim;
	if (gid >= total)
		return;
	const uint t = gid / flat_dim;
	const uint rem = gid - t * flat_dim;
	const uint f = rem / p.C;
	const uint c = rem - f * p.C;
	out_tfc[gid] = in_chw[(ulong(c) * ulong(p.H_in) + ulong(t)) * ulong(p.F) + ulong(f)];
}

/* 3. Per-row RMSNorm with optional SiLU (flags & 1) and residual add (flags & 2) */
kernel void audio_vlm_rmsnorm_f32(device const float *x [[buffer(0)]],
                                  device const float *w [[buffer(1)]],
                                  device const float *res_in [[buffer(2)]],
                                  device float *y [[buffer(3)]],
                                  constant AudioVlmNormParams &p [[buffer(4)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint tg_size [[threads_per_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint n_sg [[simdgroups_per_threadgroup]])
{
	if (row >= p.rows)
		return;
	device const float *xr = x + ulong(row) * ulong(p.dim);
	device const float *rr = res_in + ulong(row) * ulong(p.dim);
	device float *yr = y + ulong(row) * ulong(p.dim);

	threadgroup float tg_sum[32];
	float ss = 0.0f;
	for (uint i = tid; i < p.dim; i += tg_size) {
		const float v = xr[i];
		ss = fma(v, v, ss);
	}
	ss = simd_sum(ss);
	if (lane == 0u)
		tg_sum[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		float val = (lane < n_sg) ? tg_sum[lane] : 0.0f;
		val = simd_sum(val);
		if (lane == 0u)
			tg_sum[0] = rsqrt(val / float(p.dim) + p.eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float inv = tg_sum[0];

	const bool apply_silu = (p.flags & 1u) != 0u;
	const bool add_res = (p.flags & 2u) != 0u;
	for (uint i = tid; i < p.dim; i += tg_size) {
		float v = xr[i] * inv * w[i];
		if (apply_silu)
			v = silu_f32(v);
		if (add_res)
			v = fma(p.res_scale, v, rr[i]);
		yr[i] = v;
	}
}

/* 4. Per-row LayerNorm (Qwen2.5-Omni) */
kernel void audio_vlm_layernorm_f32(device const float *x [[buffer(0)]],
                                    device const float *w [[buffer(1)]],
                                    device const float *b [[buffer(2)]],
                                    device float *y [[buffer(3)]],
                                    constant AudioVlmNormParams &p [[buffer(4)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint tg_size [[threads_per_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint n_sg [[simdgroups_per_threadgroup]])
{
	if (row >= p.rows)
		return;
	device const float *xr = x + ulong(row) * ulong(p.dim);
	device float *yr = y + ulong(row) * ulong(p.dim);

	threadgroup float tg_sum[32];
	float sum = 0.0f;
	for (uint i = tid; i < p.dim; i += tg_size)
		sum += xr[i];
	sum = simd_sum(sum);
	if (lane == 0u)
		tg_sum[sg] = sum;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		float v = (lane < n_sg) ? tg_sum[lane] : 0.0f;
		v = simd_sum(v);
		if (lane == 0u)
			tg_sum[0] = v / float(p.dim);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float mean = tg_sum[0];

	float var = 0.0f;
	for (uint i = tid; i < p.dim; i += tg_size) {
		const float d = xr[i] - mean;
		var = fma(d, d, var);
	}
	var = simd_sum(var);
	if (lane == 0u)
		tg_sum[sg] = var;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		float v = (lane < n_sg) ? tg_sum[lane] : 0.0f;
		v = simd_sum(v);
		if (lane == 0u)
			tg_sum[0] = rsqrt(v / float(p.dim) + p.eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float inv = tg_sum[0];

	const bool has_bias = (p.flags & 1u) != 0u;
	for (uint i = tid; i < p.dim; i += tg_size) {
		const float nv = (xr[i] - mean) * inv;
		yr[i] = fma(nv, w[i], has_bias ? b[i] : 0.0f);
	}
}

/* 5. Clipped FP16-weight GEMM: Y[M, N] = act(clamp(clamp(X) @ W^T + bias)) + optional residual */
kernel void audio_vlm_clipped_gemm_f16(device const float *X [[buffer(0)]],
                                       device const half *W [[buffer(1)]],
                                       device const float *bias [[buffer(2)]],
                                       device const float *res [[buffer(3)]],
                                       device float *Y [[buffer(4)]],
                                       constant AudioVlmGemmParams &p [[buffer(5)]],
                                       uint2 tg_pos [[threadgroup_position_in_grid]],
                                       uint2 tid2 [[thread_position_in_threadgroup]])
{
	/* 16x16 threads computing a 32x32 output tile (2x2 per thread), TILE_K = 16 */
	constexpr uint TK = 16u;
	threadgroup float shX[32][17];
	threadgroup float shW[32][17];

	const uint row0 = tg_pos.y * 32u + tid2.y * 2u;
	const uint col0 = tg_pos.x * 32u + tid2.x * 2u;
	const bool do_clip = (p.flags & 2u) != 0u;

	float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

	for (uint k0 = 0u; k0 < p.K; k0 += TK) {
		/* Load 32x16 tile of X (2 rows per thread in tid2.y) */
		for (uint dy = 0u; dy < 2u; ++dy) {
			const uint r = tg_pos.y * 32u + tid2.y * 2u + dy;
			const uint k = k0 + tid2.x;
			float v = (r < p.M && k < p.K) ? X[ulong(r) * ulong(p.K) + ulong(k)] : 0.0f;
			if (do_clip && r < p.M && k < p.K)
				v = clamp(v, p.imin, p.imax);
			shX[tid2.y * 2u + dy][tid2.x] = v;
		}
		/* Load 32x16 tile of W (2 cols per thread in tid2.y, k in tid2.x) */
		for (uint dy = 0u; dy < 2u; ++dy) {
			const uint c = tg_pos.x * 32u + tid2.y * 2u + dy;
			const uint k = k0 + tid2.x;
			float v = (c < p.N && k < p.K)
			                  ? float(W[ulong(c) * ulong(p.K) + ulong(k)])
			                  : 0.0f;
			shW[tid2.y * 2u + dy][tid2.x] = v;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		const uint k_end = min(TK, p.K - k0);
		for (uint kk = 0u; kk < k_end; ++kk) {
			const float x0 = shX[tid2.y * 2u + 0u][kk];
			const float x1 = shX[tid2.y * 2u + 1u][kk];
			const float w0 = shW[tid2.x * 2u + 0u][kk];
			const float w1 = shW[tid2.x * 2u + 1u][kk];
			acc00 = fma(x0, w0, acc00);
			acc01 = fma(x0, w1, acc01);
			acc10 = fma(x1, w0, acc10);
			acc11 = fma(x1, w1, acc11);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	const bool has_bias = (p.flags & 1u) != 0u;
	const bool add_res = (p.flags & 4u) != 0u;
	const uint act = (p.flags >> 3) & 3u;

	float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
	for (uint dy = 0u; dy < 2u; ++dy) {
		const uint r = row0 + dy;
		if (r >= p.M)
			continue;
		for (uint dx = 0u; dx < 2u; ++dx) {
			const uint c = col0 + dx;
			if (c >= p.N)
				continue;
			float v = vals[dy][dx];
			if (has_bias)
				v += bias[c];
			if (do_clip)
				v = clamp(v, p.omin, p.omax);
			if (act == 1u)
				v = silu_f32(v);
			else if (act == 2u)
				v = audio_vlm_gelu_exact_f32(v);
			const ulong idx = ulong(r) * ulong(p.N) + ulong(c);
			if (add_res)
				v += res[idx];
			Y[idx] = v;
		}
	}
}

/* 6. Gemma 4 chunked local relative self-attention (online softmax, 4 simdgroups, hd <= 256) */
kernel void audio_vlm_gemma4_rel_attn_f32(device const float *Q [[buffer(0)]],
                                          device const float *K [[buffer(1)]],
                                          device const float *V [[buffer(2)]],
                                          device const float *rel_k [[buffer(3)]],
                                          device const float *q_scale [[buffer(4)]],
                                          device float *O [[buffer(5)]],
                                          constant AudioVlmRelAttnParams &p [[buffer(6)]],
                                          uint2 tg_pos [[threadgroup_position_in_grid]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]])
{
	const uint t = tg_pos.x;
	const uint h = tg_pos.y;
	if (t >= p.T || h >= p.n_heads || p.head_dim == 0u || p.head_dim > AVLM_ATTN_MAX_HD)
		return;

	const ulong stride = ulong(p.n_heads) * ulong(p.head_dim);
	const uint cid = t / p.chunk;
	const uint c_start = cid * p.chunk;
	const uint c_end = min(p.T, c_start + p.chunk);
	const uint k_lo = (c_start > p.c_left) ? (c_start - p.c_left) : 0u;
	const uint k_hi = min(p.T, c_end + p.c_right);

	device const float *qt = Q + ulong(t) * stride + ulong(h) * ulong(p.head_dim);

	float qreg[AVLM_ATTN_DPL];
	float acc[AVLM_ATTN_DPL];
	for (uint j = 0u; j < AVLM_ATTN_DPL; ++j) {
		const uint d = lane + 32u * j;
		qreg[j] = (d < p.head_dim) ? (qt[d] * q_scale[d]) : 0.0f;
		acc[j] = 0.0f;
	}

	float m = -INFINITY;
	float l = 0.0f;
	for (uint kp = k_lo + sg; kp < k_hi; kp += AVLM_ATTN_SGS) {
		device const float *kt = K + ulong(kp) * stride + ulong(h) * ulong(p.head_dim);
		device const float *vt = V + ulong(kp) * stride + ulong(h) * ulong(p.head_dim);
		const int rel = int(t) - int(kp);
		const int ridx = clamp(rel + p.max_right, 0, int(p.n_rel) - 1);
		device const float *rk =
			rel_k + ulong(ridx) * stride + ulong(h) * ulong(p.head_dim);

		float dot = 0.0f;
		for (uint j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint d = lane + 32u * j;
			if (d < p.head_dim)
				dot = fma(qreg[j], kt[d] + rk[d], dot);
		}
		dot = simd_sum(dot);
		if (p.logit_cap > 0.0f)
			dot = p.logit_cap * tanh(dot / p.logit_cap);

		const float m_new = max(m, dot);
		const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
		const float beta = exp(dot - m_new);
		l = l * alpha + beta;
		for (uint j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint d = lane + 32u * j;
			const float vv = (d < p.head_dim) ? vt[d] : 0.0f;
			acc[j] = fma(beta, vv, acc[j] * alpha);
		}
		m = m_new;
	}

	threadgroup float sh_m[AVLM_ATTN_SGS];
	threadgroup float sh_l[AVLM_ATTN_SGS];
	threadgroup float sh_acc[AVLM_ATTN_SGS][AVLM_ATTN_MAX_HD];

	if (lane == 0u) {
		sh_m[sg] = m;
		sh_l[sg] = l;
	}
	for (uint j = 0u; j < AVLM_ATTN_DPL; ++j) {
		const uint d = lane + 32u * j;
		if (d < p.head_dim)
			sh_acc[sg][d] = acc[j];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float gm = sh_m[0];
		for (uint s = 1u; s < AVLM_ATTN_SGS; ++s)
			gm = max(gm, sh_m[s]);
		float gl = 0.0f;
		float w_sg[AVLM_ATTN_SGS];
		for (uint s = 0u; s < AVLM_ATTN_SGS; ++s) {
			w_sg[s] = (sh_l[s] > 0.0f) ? exp(sh_m[s] - gm) : 0.0f;
			gl += sh_l[s] * w_sg[s];
		}
		const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
		device float *ot = O + ulong(t) * stride + ulong(h) * ulong(p.head_dim);
		for (uint j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint d = lane + 32u * j;
			if (d < p.head_dim) {
				float sum = 0.0f;
				for (uint s = 0u; s < AVLM_ATTN_SGS; ++s)
					sum = fma(w_sg[s], sh_acc[s][d], sum);
				ot[d] = sum * inv;
			}
		}
	}
}

/* 7. GLU split: [T, 2*H] -> [T, H], y = a * sigmoid(b) */
kernel void audio_vlm_glu_f32(device const float *src [[buffer(0)]],
                              device float *dst [[buffer(1)]],
                              constant AudioVlmGluParams &p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]])
{
	const uint total = p.T * p.H;
	if (gid >= total)
		return;
	const uint t = gid / p.H;
	const uint c = gid - t * p.H;
	const ulong base = ulong(t) * ulong(2u * p.H) + ulong(c);
	dst[gid] = src[base] * sigmoid_f32(src[base + ulong(p.H)]);
}

/* 8. Causal depthwise Conv1d: [T, H] * [H, K] -> [T, H] with left-pad K-1 */
kernel void audio_vlm_causal_dw_conv1d_f32(device const float *src [[buffer(0)]],
                                           device const float *w [[buffer(1)]],
                                           device float *dst [[buffer(2)]],
                                           constant AudioVlmDwConvParams &p [[buffer(3)]],
                                           uint gid [[thread_position_in_grid]])
{
	const uint total = p.T * p.H;
	if (gid >= total)
		return;
	const uint t = gid / p.H;
	const uint c = gid - t * p.H;
	const int lpad = int(p.K) - 1;
	device const float *wc = w + ulong(c) * ulong(p.K);
	float acc = 0.0f;
	for (uint k = 0u; k < p.K; ++k) {
		const int pos = int(t) - lpad + int(k);
		if (pos >= 0 && pos < int(p.T))
			acc = fma(src[ulong(pos) * ulong(p.H) + ulong(c)], wc[k], acc);
	}
	dst[gid] = acc;
}

/* 9. Qwen2.5-Omni Conv1d (k=3, pad=1, stride=1|2) + exact GELU + optional transpose & pos add */
kernel void audio_vlm_omni_conv1d_gelu_f16(device const float *in [[buffer(0)]],
                                           device const half *w [[buffer(1)]],
                                           device const float *bias [[buffer(2)]],
                                           device const float *pos_emb [[buffer(3)]],
                                           device float *out [[buffer(4)]],
                                           constant AudioVlmOmniConvParams &p [[buffer(5)]],
                                           uint2 gid [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint o = gid.y;
	if (t >= p.out_len || o >= p.out_ch)
		return;
	const bool has_bias = (p.flags & 1u) != 0u;
	const bool transpose_out = (p.flags & 2u) != 0u;
	const bool add_pos = (p.flags & 4u) != 0u;

	float acc = has_bias ? bias[o] : 0.0f;
	const ulong w_row = ulong(o) * ulong(p.in_ch) * 3ul;
	const int t_base = int(t * p.stride) - 1;
	for (uint ic = 0u; ic < p.in_ch; ++ic) {
		device const float *xin = in + ulong(ic) * ulong(p.in_len);
		device const half *wk = w + w_row + ulong(ic) * 3ul;
		for (int k = 0; k < 3; ++k) {
			const int pos = t_base + k;
			if (pos >= 0 && pos < int(p.in_len))
				acc = fma(xin[pos], float(wk[k]), acc);
		}
	}
	float v = audio_vlm_gelu_exact_f32(acc);
	if (transpose_out) {
		const ulong idx = ulong(t) * ulong(p.out_ch) + ulong(o);
		if (add_pos)
			v += pos_emb[idx];
		out[idx] = v;
	} else {
		out[ulong(o) * ulong(p.out_len) + ulong(t)] = v;
	}
}

/* 10. Qwen2.5-Omni bidirectional MHA (online softmax, 4 simdgroups, hd <= 256) */
kernel void audio_vlm_full_mha_f32(device const float *Q [[buffer(0)]],
                                   device const float *K [[buffer(1)]],
                                   device const float *V [[buffer(2)]],
                                   device float *O [[buffer(3)]],
                                   constant AudioVlmFullMhaParams &p [[buffer(4)]],
                                   uint2 tg_pos [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]])
{
	const uint t = tg_pos.x;
	const uint h = tg_pos.y;
	if (t >= p.T || h >= p.n_heads || p.head_dim == 0u || p.head_dim > AVLM_ATTN_MAX_HD)
		return;

	const ulong stride = ulong(p.n_heads) * ulong(p.head_dim);
	device const float *qt = Q + ulong(t) * stride + ulong(h) * ulong(p.head_dim);

	float qreg[AVLM_ATTN_DPL];
	float acc[AVLM_ATTN_DPL];
	for (uint j = 0u; j < AVLM_ATTN_DPL; ++j) {
		const uint d = lane + 32u * j;
		qreg[j] = (d < p.head_dim) ? qt[d] : 0.0f;
		acc[j] = 0.0f;
	}

	float m = -INFINITY;
	float l = 0.0f;
	for (uint kp = sg; kp < p.T; kp += AVLM_ATTN_SGS) {
		device const float *kt = K + ulong(kp) * stride + ulong(h) * ulong(p.head_dim);
		device const float *vt = V + ulong(kp) * stride + ulong(h) * ulong(p.head_dim);

		float dot = 0.0f;
		for (uint j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint d = lane + 32u * j;
			if (d < p.head_dim)
				dot = fma(qreg[j], kt[d], dot);
		}
		dot = simd_sum(dot) * p.scale;

		const float m_new = max(m, dot);
		const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
		const float beta = exp(dot - m_new);
		l = l * alpha + beta;
		for (uint j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint d = lane + 32u * j;
			const float vv = (d < p.head_dim) ? vt[d] : 0.0f;
			acc[j] = fma(beta, vv, acc[j] * alpha);
		}
		m = m_new;
	}

	threadgroup float sh_m[AVLM_ATTN_SGS];
	threadgroup float sh_l[AVLM_ATTN_SGS];
	threadgroup float sh_acc[AVLM_ATTN_SGS][AVLM_ATTN_MAX_HD];

	if (lane == 0u) {
		sh_m[sg] = m;
		sh_l[sg] = l;
	}
	for (uint j = 0u; j < AVLM_ATTN_DPL; ++j) {
		const uint d = lane + 32u * j;
		if (d < p.head_dim)
			sh_acc[sg][d] = acc[j];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float gm = sh_m[0];
		for (uint s = 1u; s < AVLM_ATTN_SGS; ++s)
			gm = max(gm, sh_m[s]);
		float gl = 0.0f;
		float w_sg[AVLM_ATTN_SGS];
		for (uint s = 0u; s < AVLM_ATTN_SGS; ++s) {
			w_sg[s] = (sh_l[s] > 0.0f) ? exp(sh_m[s] - gm) : 0.0f;
			gl += sh_l[s] * w_sg[s];
		}
		const float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
		device float *ot = O + ulong(t) * stride + ulong(h) * ulong(p.head_dim);
		for (uint j = 0u; j < AVLM_ATTN_DPL; ++j) {
			const uint d = lane + 32u * j;
			if (d < p.head_dim) {
				float sum = 0.0f;
				for (uint s = 0u; s < AVLM_ATTN_SGS; ++s)
					sum = fma(w_sg[s], sh_acc[s][d], sum);
				ot[d] = sum * inv;
			}
		}
	}
}

/* 11. AvgPool1d k=2, s=2: [T2, H] -> [T3, H] */
kernel void audio_vlm_avgpool1d_k2_f32(device const float *src [[buffer(0)]],
                                       device float *dst [[buffer(1)]],
                                       constant AudioVlmPoolParams &p [[buffer(2)]],
                                       uint gid [[thread_position_in_grid]])
{
	const uint total = p.T3 * p.H;
	if (gid >= total)
		return;
	const uint t = gid / p.H;
	const uint d = gid - t * p.H;
	const uint s0 = t * 2u;
	const uint s1 = min(p.T2 - 1u, s0 + 1u);
	dst[gid] = 0.5f * (src[ulong(s0) * ulong(p.H) + ulong(d)] +
	                   src[ulong(s1) * ulong(p.H) + ulong(d)]);
}

#endif /* CINDER_ENGINE_AUDIO_VLM_OPS_METAL */
