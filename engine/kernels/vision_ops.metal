/*
 * Cinder: engine/kernels/vision_ops.metal
 *
 * Vision-encoder (ViT) kernels for MetalVisionBackend (Qwen3-VL, Pixtral, SigLIP):
 *
 *   vision_gemm_f16            C[M,N] = A[M,K] (FP32) x B[N,K]^T (FP16 weights) + bias[N] (FP32)
 *   vision_layernorm           per-row LayerNorm (weight / optional bias, FP32)
 *   vision_rmsnorm             per-row RMSNorm (optional Gemma 1 + weight)
 *   vision_rope_2d             2D rotary embedding of Q and K inside a fused [N, 3 * D] qkv buffer
 *   vision_flash_attn_bidir    tiled online-softmax bidirectional attention (Br = 16, Bc = 32)
 *   vision_gelu_tanh / vision_gelu_exact / vision_swiglu / vision_add_residual
 *   vision_avg_pool_2d         SigLIP (Gemma) k x k average pooling
 *   vision_spatial_unfold      Pixtral torch.unfold spatial patch-merger gather
 *
 * All kernels are plain FP32 accumulation and are exact transliterations of the CpuVisionBackend
 * reference in engine/vision_cpu.cpp. No device or threadgroup atomics are used and no N x N
 * attention matrix is materialized. This module must be #included by metal_ops.metal after
 * metal_params.h / metal_common.metal; it redefines nothing from them and never includes a
 * quant_*.metal module (ADR 0002). Everything new is prefixed VISION_ / vision_.
 */
#ifndef CINDER_METAL_VISION_OPS_METAL
#define CINDER_METAL_VISION_OPS_METAL

constant uint VISION_GEMM_TILE = 32u;  /* BM = BN = BK */
constant uint VISION_NORM_TG   = 256u; /* threads per norm threadgroup (8 simdgroups) */
constant uint VISION_FA_BR     = 16u;  /* query rows per threadgroup */
constant uint VISION_FA_BC     = 32u;  /* KV columns per tile */
constant uint VISION_FA_THREADS = 128u;
constant uint VISION_FA_MAX_HD = 256u;
constant uint VISION_FA_DCHUNK = 32u;
constant uint VISION_FA_KLD    = 33u;  /* padded row stride of the staged K chunk */

/* -------------------------------------------------------------------------- */
/* GEMM: 32 x 32 x 32 tiles, 4 simdgroups each owning a 16 x 16 output block    */
/* Grid: (ceil(N / 32), ceil(M / 32)) threadgroups of 128 threads              */
/* -------------------------------------------------------------------------- */

kernel void vision_gemm_f16(device const float *A     [[buffer(0)]],
			    device const half  *B     [[buffer(1)]],
			    device const float *bias  [[buffer(2)]],
			    device float       *C     [[buffer(3)]],
			    constant VisionGemmParams &p [[buffer(4)]],
			    uint2 tg                  [[threadgroup_position_in_grid]],
			    uint  tid                 [[thread_index_in_threadgroup]],
			    uint  sg                  [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_A[VISION_GEMM_TILE * VISION_GEMM_TILE]; /* [m][k] */
	threadgroup float sh_B[VISION_GEMM_TILE * VISION_GEMM_TILE]; /* [k][n] */
	threadgroup float sh_C[VISION_GEMM_TILE * VISION_GEMM_TILE]; /* [m][n] */

	const uint m0   = tg.y * VISION_GEMM_TILE;
	const uint n0   = tg.x * VISION_GEMM_TILE;
	const uint sg_m = sg >> 1;
	const uint sg_n = sg & 1u;

	simdgroup_float8x8 acc[2][2];
	for (uint i = 0u; i < 2u; i++)
		for (uint j = 0u; j < 2u; j++)
			acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

	for (uint k0 = 0u; k0 < p.K; k0 += VISION_GEMM_TILE) {
		for (uint e = tid; e < VISION_GEMM_TILE * VISION_GEMM_TILE; e += 128u) {
			const uint rl = e >> 5; /* tile row: m for A, n for B */
			const uint kl = e & 31u;
			const uint gk = k0 + kl;
			const uint gm = m0 + rl;
			const uint gn = n0 + rl;
			sh_A[rl * VISION_GEMM_TILE + kl] =
				(gm < p.M && gk < p.K) ? A[ulong(gm) * ulong(p.K) + ulong(gk)] : 0.0f;
			sh_B[kl * VISION_GEMM_TILE + rl] =
				(gn < p.N && gk < p.K) ? float(B[ulong(gn) * ulong(p.K) + ulong(gk)]) : 0.0f;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		for (uint kk = 0u; kk < VISION_GEMM_TILE / 8u; kk++) {
			simdgroup_float8x8 a[2];
			simdgroup_float8x8 b[2];
			for (uint i = 0u; i < 2u; i++)
				simdgroup_load(a[i], sh_A + (sg_m * 16u + i * 8u) * VISION_GEMM_TILE + kk * 8u,
					       VISION_GEMM_TILE);
			for (uint j = 0u; j < 2u; j++)
				simdgroup_load(b[j], sh_B + (kk * 8u) * VISION_GEMM_TILE + sg_n * 16u + j * 8u,
					       VISION_GEMM_TILE);
			for (uint i = 0u; i < 2u; i++)
				for (uint j = 0u; j < 2u; j++)
					simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	for (uint i = 0u; i < 2u; i++)
		for (uint j = 0u; j < 2u; j++)
			simdgroup_store(acc[i][j],
					sh_C + (sg_m * 16u + i * 8u) * VISION_GEMM_TILE + sg_n * 16u + j * 8u,
					VISION_GEMM_TILE);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint e = tid; e < VISION_GEMM_TILE * VISION_GEMM_TILE; e += 128u) {
		const uint ml = e >> 5;
		const uint nl = e & 31u;
		const uint gm = m0 + ml;
		const uint gn = n0 + nl;
		if (gm < p.M && gn < p.N) {
			float v = sh_C[e];
			if (p.has_bias != 0u)
				v += bias[gn];
			C[ulong(gm) * ulong(p.N) + ulong(gn)] = v;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Norms: one 256-thread threadgroup per row (in-place safe)                   */
/* -------------------------------------------------------------------------- */

inline float vision_block_sum(float v, threadgroup float *scratch, uint tid)
{
	v = simd_sum(v);
	if ((tid & 31u) == 0u)
		scratch[tid >> 5] = v;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float r = 0.0f;
	for (uint i = 0u; i < VISION_NORM_TG / 32u; i++)
		r += scratch[i];
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return r;
}

kernel void vision_layernorm(device const float *x   [[buffer(0)]],
			     device const float *w   [[buffer(1)]],
			     device const float *b   [[buffer(2)]],
			     device float       *out [[buffer(3)]],
			     constant VisionNormParams &p [[buffer(4)]],
			     uint row                [[threadgroup_position_in_grid]],
			     uint tid                [[thread_index_in_threadgroup]])
{
	threadgroup float scratch[VISION_NORM_TG / 32u];
	if (row >= p.rows)
		return;
	device const float *xi = x + ulong(row) * ulong(p.dim);
	device float       *yo = out + ulong(row) * ulong(p.dim);

	float s = 0.0f;
	for (uint i = tid; i < p.dim; i += VISION_NORM_TG)
		s += xi[i];
	const float mean = vision_block_sum(s, scratch, tid) / float(p.dim);

	float v = 0.0f;
	for (uint i = tid; i < p.dim; i += VISION_NORM_TG) {
		const float d = xi[i] - mean;
		v += d * d;
	}
	const float var = vision_block_sum(v, scratch, tid) / float(p.dim);
	const float inv = 1.0f / precise::sqrt(var + p.eps);

	for (uint i = tid; i < p.dim; i += VISION_NORM_TG) {
		float y = (xi[i] - mean) * inv;
		if (p.has_weight != 0u)
			y *= w[i];
		if (p.has_bias != 0u)
			y += b[i];
		yo[i] = y;
	}
}

kernel void vision_rmsnorm(device const float *x   [[buffer(0)]],
			   device const float *w   [[buffer(1)]],
			   device float       *out [[buffer(2)]],
			   constant VisionNormParams &p [[buffer(3)]],
			   uint row                [[threadgroup_position_in_grid]],
			   uint tid                [[thread_index_in_threadgroup]])
{
	threadgroup float scratch[VISION_NORM_TG / 32u];
	if (row >= p.rows)
		return;
	device const float *xi = x + ulong(row) * ulong(p.dim);
	device float       *yo = out + ulong(row) * ulong(p.dim);

	float ss = 0.0f;
	for (uint i = tid; i < p.dim; i += VISION_NORM_TG)
		ss += xi[i] * xi[i];
	const float tot = vision_block_sum(ss, scratch, tid);
	const float inv = 1.0f / precise::sqrt(tot / float(p.dim) + p.eps);

	for (uint i = tid; i < p.dim; i += VISION_NORM_TG) {
		float wi = 1.0f;
		if (p.has_weight != 0u)
			wi = (p.add_one != 0u) ? (1.0f + w[i]) : w[i];
		yo[i] = xi[i] * inv * wi;
	}
}

/* -------------------------------------------------------------------------- */
/* 2D RoPE on the Q and K parts of qkv[N, 3 * D]                               */
/*   pair i rotates elements (i, i + head_dim / 2); the first head_dim / 4      */
/*   pairs use the row index, the rest the column index. inv_freq[head_dim/2]  */
/*   is built on the host (Qwen3-VL split halves vs Pixtral even / odd freqs).  */
/* -------------------------------------------------------------------------- */

kernel void vision_rope_2d(device float        *qkv      [[buffer(0)]],
			   device const uint   *h_idx    [[buffer(1)]],
			   device const uint   *w_idx    [[buffer(2)]],
			   device const float  *inv_freq [[buffer(3)]],
			   constant VisionRopeParams &p  [[buffer(4)]],
			   uint gid                      [[thread_position_in_grid]])
{
	const uint half_hd = p.head_dim >> 1;
	const uint quarter = half_hd >> 1;
	const ulong total  = ulong(p.n_tokens) * 2ul * ulong(p.n_heads) * ulong(half_hd);
	if (ulong(gid) >= total)
		return;

	const uint i    = gid % half_hd;
	uint       rest = gid / half_hd;
	const uint h    = rest % p.n_heads;
	rest /= p.n_heads;
	const uint part = rest & 1u; /* 0 = Q, 1 = K */
	const uint t    = rest >> 1;

	const uint  pos = (i < quarter) ? h_idx[t] : w_idx[t];
	const float ang = float(pos) * inv_freq[i];
	const float c   = precise::cos(ang);
	const float s   = precise::sin(ang);

	device float *v = qkv + ulong(t) * 3ul * ulong(p.hidden) + ulong(part) * ulong(p.hidden) +
			  ulong(h) * ulong(p.head_dim);
	const float a = v[i];
	const float b = v[i + half_hd];
	v[i]          = a * c - b * s;
	v[i + half_hd] = b * c + a * s;
}

/* -------------------------------------------------------------------------- */
/* Bidirectional tiled online-softmax attention                                */
/*   Grid: (n_segments * ceil(seg_len / 16), n_heads) threadgroups of 128      */
/*   Thread (r = tid / 8, sub = tid % 8) owns query row r, score columns       */
/*   sub + 8c (c < 4) of every 32-key tile, and output dims sub + 8k.          */
/*   head_dim <= 256 (any value). Tokens attend only inside their own segment. */
/* -------------------------------------------------------------------------- */

kernel void vision_flash_attn_bidir(device const float *qkv [[buffer(0)]],
				    device float       *ctx [[buffer(1)]],
				    constant VisionAttnParams &p [[buffer(2)]],
				    uint2 tg                [[threadgroup_position_in_grid]],
				    uint  tid               [[thread_index_in_threadgroup]])
{
	threadgroup float sh_Q[VISION_FA_BR * VISION_FA_MAX_HD];
	threadgroup float sh_K[VISION_FA_BC * VISION_FA_KLD];
	threadgroup float sh_S[VISION_FA_BR * VISION_FA_BC];

	const uint head          = tg.y;
	const uint tiles_per_seg = (p.seg_len + VISION_FA_BR - 1u) / VISION_FA_BR;
	const uint seg           = tg.x / tiles_per_seg;
	const uint tile          = tg.x % tiles_per_seg;
	const uint seg_base      = seg * p.seg_len;
	const uint q_local0      = tile * VISION_FA_BR;
	const uint qn            = min(VISION_FA_BR, p.seg_len - q_local0);

	const uint  hd         = p.head_dim;
	const uint  D          = p.hidden;
	const ulong row_stride = 3ul * ulong(D);
	const uint  r          = tid >> 3;
	const uint  sub        = tid & 7u;

	for (uint e = tid; e < VISION_FA_BR * hd; e += VISION_FA_THREADS) {
		const uint rr = e / hd;
		const uint d  = e % hd;
		sh_Q[rr * VISION_FA_MAX_HD + d] =
			(rr < qn) ? qkv[ulong(seg_base + q_local0 + rr) * row_stride + ulong(head) * ulong(hd) + ulong(d)]
				  : 0.0f;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	float o[VISION_FA_MAX_HD / 8u];
	for (uint k = 0u; k < VISION_FA_MAX_HD / 8u; k++)
		o[k] = 0.0f;
	float m_i = -1.0e30f;
	float l_i = 0.0f;
	const uint n_od = (hd + 7u) >> 3;

	const uint n_tiles = (p.seg_len + VISION_FA_BC - 1u) / VISION_FA_BC;
	for (uint kt = 0u; kt < n_tiles; kt++) {
		const uint k0 = kt * VISION_FA_BC;
		const uint kn = min(VISION_FA_BC, p.seg_len - k0);

		float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
		for (uint dc = 0u; dc < hd; dc += VISION_FA_DCHUNK) {
			const uint dn = min(VISION_FA_DCHUNK, hd - dc);
			for (uint e = tid; e < VISION_FA_BC * VISION_FA_DCHUNK; e += VISION_FA_THREADS) {
				const uint j  = e >> 5;
				const uint dd = e & 31u;
				float v = 0.0f;
				if (j < kn && dd < dn)
					v = qkv[ulong(seg_base + k0 + j) * row_stride + ulong(D) +
						ulong(head) * ulong(hd) + ulong(dc + dd)];
				sh_K[j * VISION_FA_KLD + dd] = v;
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			for (uint dd = 0u; dd < dn; dd++) {
				const float q = sh_Q[r * VISION_FA_MAX_HD + dc + dd];
				for (uint c = 0u; c < 4u; c++)
					s[c] += q * sh_K[(sub + 8u * c) * VISION_FA_KLD + dd];
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}

		float tmax = -1.0e30f;
		for (uint c = 0u; c < 4u; c++) {
			s[c] = ((sub + 8u * c) < kn) ? (s[c] * p.scale) : -1.0e30f;
			tmax = max(tmax, s[c]);
		}
		tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
		tmax = max(tmax, simd_shuffle_xor(tmax, 2u));
		tmax = max(tmax, simd_shuffle_xor(tmax, 4u));

		const float m_new = max(m_i, tmax);
		const float alpha = precise::exp(m_i - m_new);
		float psum = 0.0f;
		for (uint c = 0u; c < 4u; c++) {
			const uint  j  = sub + 8u * c;
			const float pc = (j < kn) ? precise::exp(s[c] - m_new) : 0.0f;
			sh_S[r * VISION_FA_BC + j] = pc;
			psum += pc;
		}
		psum += simd_shuffle_xor(psum, 1u);
		psum += simd_shuffle_xor(psum, 2u);
		psum += simd_shuffle_xor(psum, 4u);
		l_i = l_i * alpha + psum;
		m_i = m_new;
		threadgroup_barrier(mem_flags::mem_threadgroup);

		for (uint k = 0u; k < n_od; k++)
			o[k] *= alpha;
		for (uint j = 0u; j < kn; j++) {
			const float pj = sh_S[r * VISION_FA_BC + j];
			device const float *vrow = qkv + ulong(seg_base + k0 + j) * row_stride + 2ul * ulong(D) +
						   ulong(head) * ulong(hd);
			for (uint k = 0u; k < n_od; k++) {
				const uint d = sub + 8u * k;
				if (d < hd)
					o[k] += pj * vrow[d];
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	if (r < qn) {
		const float inv = 1.0f / l_i;
		device float *dst = ctx + ulong(seg_base + q_local0 + r) * ulong(D) + ulong(head) * ulong(hd);
		for (uint k = 0u; k < n_od; k++) {
			const uint d = sub + 8u * k;
			if (d < hd)
				dst[d] = o[k] * inv;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Element-wise kernels                                                        */
/* -------------------------------------------------------------------------- */

kernel void vision_gelu_tanh(device float *x [[buffer(0)]],
			     constant VisionEltParams &p [[buffer(1)]],
			     uint gid [[thread_position_in_grid]])
{
	if (gid >= p.n)
		return;
	const float v = x[gid];
	x[gid] = 0.5f * v * (1.0f + precise::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}

/* erf(x): Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7). */
inline float vision_erf(float x)
{
	const float ax = fabs(x);
	const float t  = 1.0f / (1.0f + 0.3275911f * ax);
	const float y  = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t -
				  0.284496736f) * t + 0.254829592f) * t * precise::exp(-ax * ax);
	return (x < 0.0f) ? -y : y;
}

kernel void vision_gelu_exact(device float *x [[buffer(0)]],
			      constant VisionEltParams &p [[buffer(1)]],
			      uint gid [[thread_position_in_grid]])
{
	if (gid >= p.n)
		return;
	const float v = x[gid];
	x[gid] = 0.5f * v * (1.0f + vision_erf(v * 0.7071067811865476f));
}

/* out[i] = silu(gate[i]) * up[i]  (out may alias gate) */
kernel void vision_swiglu(device const float *gate [[buffer(0)]],
			  device const float *up   [[buffer(1)]],
			  device float       *out  [[buffer(2)]],
			  constant VisionEltParams &p [[buffer(3)]],
			  uint gid [[thread_position_in_grid]])
{
	if (gid >= p.n)
		return;
	const float g = gate[gid];
	out[gid] = (g / (1.0f + precise::exp(-g))) * up[gid];
}

kernel void vision_add_residual(device float       *x [[buffer(0)]],
				device const float *y [[buffer(1)]],
				constant VisionEltParams &p [[buffer(2)]],
				uint gid [[thread_position_in_grid]])
{
	if (gid >= p.n)
		return;
	x[gid] += y[gid];
}

/* -------------------------------------------------------------------------- */
/* Spatial reorder kernels                                                     */
/* -------------------------------------------------------------------------- */

/* x [grid_t * grid_h * grid_w, dim] -> out [grid_t * (grid_h / k) * (grid_w / k), dim] */
kernel void vision_avg_pool_2d(device const float *x   [[buffer(0)]],
			       device float       *out [[buffer(1)]],
			       constant VisionPoolParams &p [[buffer(2)]],
			       uint gid [[thread_position_in_grid]])
{
	const uint oh = p.grid_h / p.k;
	const uint ow = p.grid_w / p.k;
	const ulong total = ulong(p.grid_t) * ulong(oh) * ulong(ow) * ulong(p.dim);
	if (ulong(gid) >= total)
		return;
	const uint d   = gid % p.dim;
	uint       tok = gid / p.dim;
	const uint pw  = tok % ow;
	tok /= ow;
	const uint ph  = tok % oh;
	const uint t   = tok / oh;

	const ulong seg = ulong(p.grid_h) * ulong(p.grid_w);
	float acc = 0.0f;
	for (uint kh = 0u; kh < p.k; kh++)
		for (uint kw = 0u; kw < p.k; kw++)
			acc += x[(ulong(t) * seg + ulong(ph * p.k + kh) * ulong(p.grid_w) + ulong(pw * p.k + kw)) *
					 ulong(p.dim) + ulong(d)];
	out[gid] = acc * (1.0f / float(p.k * p.k));
}

/*
 * Pixtral spatial patch merger gather (torch.unfold channel order d * m^2 + kh * m + kw):
 * x [grid_t * grid_h * grid_w, dim] -> out [grid_t * (grid_h / m) * (grid_w / m), m^2 * dim]
 */
kernel void vision_spatial_unfold(device const float *x   [[buffer(0)]],
				  device float       *out [[buffer(1)]],
				  constant VisionUnfoldParams &p [[buffer(2)]],
				  uint gid [[thread_position_in_grid]])
{
	const uint mm = p.m * p.m;
	const uint mh = p.grid_h / p.m;
	const uint mw = p.grid_w / p.m;
	const ulong width = ulong(mm) * ulong(p.dim);
	const ulong total = ulong(p.grid_t) * ulong(mh) * ulong(mw) * width;
	if (ulong(gid) >= total)
		return;
	const uint col = uint(ulong(gid) % width);
	uint       row = uint(ulong(gid) / width);
	const uint d   = col / mm;
	const uint kk  = col % mm;
	const uint kh  = kk / p.m;
	const uint kw  = kk % p.m;
	const uint bw  = row % mw;
	row /= mw;
	const uint bh  = row % mh;
	const uint t   = row / mh;

	const ulong seg = ulong(p.grid_h) * ulong(p.grid_w);
	out[gid] = x[(ulong(t) * seg + ulong(bh * p.m + kh) * ulong(p.grid_w) + ulong(bw * p.m + kw)) *
			     ulong(p.dim) + ulong(d)];
}

#endif /* CINDER_METAL_VISION_OPS_METAL */
