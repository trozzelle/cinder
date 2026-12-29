/*
 * Cinder: engine/kernels/parakeet_ops.metal
 *
 * Parakeet FastConformer-TDT Metal 4 MSL compute kernels for MetalParakeetBackend:
 *   parakeet_transpose_f32           2D matrix transpose
 *   parakeet_conv2d_f32              2D convolution (general + depthwise groups, stride, pad, ReLU)
 *   parakeet_subsampling_flatten_f32 [C, T, W] -> [T, C * W] flatten
 *   parakeet_scale_f32               in-place tensor scaling (xscaling)
 *   parakeet_layernorm_f32           per-row LayerNorm (FP32 weight & bias)
 *   parakeet_silu_f32                in-place SiLU activation
 *   parakeet_glu_f32                 GLU activation a * sigmoid(b) along 2*d -> d
 *   parakeet_dw_conv1d_silu_f32      depthwise Conv1d (sym pad (K-1)/2, BN folded) + SiLU
 *   parakeet_scaled_res_add_f32      scaled residual addition (y += scale * x)
 *   parakeet_gemm_f16_f32            tiled 32x32x32 simdgroup_float8x8 GEMM (FP16 weights, FP32 acc)
 *   parakeet_gemv_f16_f32            simd-reduced small-M GEMV/GEMM (FP16 weights, FP32 acc)
 *   parakeet_rel_pos_attn_f32        RelPos MHSA with pos_bias_u/v, relative shift, online softmax
 *   parakeet_lstm_step_f32           single-token [i, f, g, o] LSTM gate update
 *   parakeet_joint_relu_f32          ReLU(enc_proj[frame] + pred_proj)
 *
 * Included by metal_ops.metal; uses zero atomics.
 */
#ifndef CINDER_METAL_PARAKEET_OPS_METAL
#define CINDER_METAL_PARAKEET_OPS_METAL

constant uint PARAKEET_GEMM_TILE   = 32u;
constant uint PARAKEET_NORM_TG     = 256u;
constant uint PARAKEET_ATTN_TG     = 128u;
constant uint PARAKEET_ATTN_MAX_HD = 512u;
constant uint PARAKEET_ATTN_ACC    = PARAKEET_ATTN_MAX_HD / PARAKEET_ATTN_TG;

struct ParakeetTransposeParams {
	uint rows;
	uint cols;
	uint pad0;
	uint pad1;
};

struct ParakeetSubsampleFlattenParams {
	uint C;
	uint T_enc;
	uint W;
	uint pad0;
};

struct ParakeetScaleParams {
	uint  count;
	float scale;
	uint  pad0;
	uint  pad1;
};

struct ParakeetConv2dParams {
	uint in_h;
	uint in_w;
	uint out_h;
	uint out_w;
	uint in_ch;
	uint out_ch;
	uint kh;
	uint kw;
	uint groups;
	uint stride;
	uint pad;
	uint apply_relu;
};

struct ParakeetLayerNormParams {
	uint  rows;
	uint  dim;
	uint  x_elem_offset;
	float eps;
};

struct ParakeetElemParams {
	uint count;
	uint pad0;
	uint pad1;
	uint pad2;
};

struct ParakeetGluParams {
	uint rows;
	uint dim;
	uint pad0;
	uint pad1;
};

struct ParakeetDwConv1dParams {
	uint T;
	uint channels;
	uint kernel_size;
	uint pad0;
};

struct ParakeetScaledResAddParams {
	uint  count;
	float scale;
	uint  pad0;
	uint  pad1;
};

struct ParakeetGemmParams {
	uint M;
	uint N;
	uint K;
	uint has_bias;
	uint add_residual;
	uint a_elem_offset;
	uint pad0;
	uint pad1;
};

struct ParakeetRelPosAttnParams {
	uint  T;
	uint  n_heads;
	uint  head_dim;
	float scale;
};

struct ParakeetLstmStepParams {
	uint hidden_size;
	uint pad0;
	uint pad1;
	uint pad2;
};

struct ParakeetJointReluParams {
	uint dim;
	uint enc_elem_offset;
	uint pad0;
	uint pad1;
};

inline float parakeet_sigmoid_f32(float x)
{
	if (x >= 0.0f) {
		const float z = precise::exp(-x);
		return 1.0f / (1.0f + z);
	}
	const float z = precise::exp(x);
	return z / (1.0f + z);
}

inline float parakeet_silu_f32(float x)
{
	return x * parakeet_sigmoid_f32(x);
}

inline float parakeet_tanh_f32(float x)
{
	if (x > 20.0f)
		return 1.0f;
	if (x < -20.0f)
		return -1.0f;
	return precise::tanh(x);
}

inline float parakeet_tg_sum(float v, threadgroup float *red, uint sg, uint lane, uint n_sg)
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

inline float parakeet_tg_max(float v, threadgroup float *red, uint sg, uint lane, uint n_sg)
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
/* Pre-encode subsampling helpers: transpose, conv2d, flatten, scale          */
/* -------------------------------------------------------------------------- */

kernel void parakeet_transpose_f32(device const float              *in  [[buffer(0)]],
				   device float                    *out [[buffer(1)]],
				   constant ParakeetTransposeParams &p  [[buffer(2)]],
				   uint gid                             [[thread_position_in_grid]])
{
	const ulong total = ulong(p.rows) * ulong(p.cols);
	if (ulong(gid) >= total)
		return;
	const uint r = gid / p.cols;
	const uint c = gid % p.cols;
	out[ulong(c) * ulong(p.rows) + ulong(r)] = in[gid];
}

/*
 * 2D convolution (general + depthwise groups, stride, symmetric pad, optional ReLU).
 *   in:  [groups * in_ch, in_h, in_w] FP32
 *   w:   [out_ch, in_ch, kh, kw] FP32
 *   b:   [out_ch] FP32
 *   out: [out_ch, out_h, out_w] FP32
 *   Grid: (ceil(out_w/8), ceil(out_h/8), out_ch) threadgroups of (8, 8, 1)
 */
kernel void parakeet_conv2d_f32(device const float           *in  [[buffer(0)]],
				device const float           *w   [[buffer(1)]],
				device const float           *b   [[buffer(2)]],
				device float                 *out [[buffer(3)]],
				constant ParakeetConv2dParams &p  [[buffer(4)]],
				uint3 gid                         [[thread_position_in_grid]])
{
	const uint ow = gid.x;
	const uint oh = gid.y;
	const uint o  = gid.z;
	if (ow >= p.out_w || oh >= p.out_h || o >= p.out_ch)
		return;

	const uint out_per_group = p.out_ch / p.groups;
	const uint g = o / out_per_group;
	const uint ic_base = g * p.in_ch;
	const int h0 = int(oh * p.stride) - int(p.pad);
	const int w0 = int(ow * p.stride) - int(p.pad);

	float acc = b[o];
	device const float *wo = w + ulong(o) * ulong(p.in_ch) * ulong(p.kh) * ulong(p.kw);
	for (uint ic = 0u; ic < p.in_ch; ic++) {
		device const float *xin = in + ulong(ic_base + ic) * ulong(p.in_h) * ulong(p.in_w);
		device const float *wic = wo + ulong(ic) * ulong(p.kh) * ulong(p.kw);
		for (uint kh_i = 0u; kh_i < p.kh; kh_i++) {
			const int ih = h0 + int(kh_i);
			if (ih < 0 || ih >= int(p.in_h))
				continue;
			device const float *xrow = xin + ulong(ih) * ulong(p.in_w);
			device const float *wrow = wic + ulong(kh_i) * ulong(p.kw);
			for (uint kw_i = 0u; kw_i < p.kw; kw_i++) {
				const int iw = w0 + int(kw_i);
				if (iw < 0 || iw >= int(p.in_w))
					continue;
				acc = fma(xrow[iw], wrow[kw_i], acc);
			}
		}
	}
	if (p.apply_relu != 0u && acc < 0.0f)
		acc = 0.0f;
	out[(ulong(o) * ulong(p.out_h) + ulong(oh)) * ulong(p.out_w) + ulong(ow)] = acc;
}

/* [C, T_enc, W] -> [T_enc, C * W] */
kernel void parakeet_subsampling_flatten_f32(device const float                    *in  [[buffer(0)]],
					     device float                          *out [[buffer(1)]],
					     constant ParakeetSubsampleFlattenParams &p [[buffer(2)]],
					     uint gid                                   [[thread_position_in_grid]])
{
	const uint cw = p.C * p.W;
	const ulong total = ulong(p.T_enc) * ulong(cw);
	if (ulong(gid) >= total)
		return;
	const uint t   = gid / cw;
	const uint rem = gid % cw;
	const uint c   = rem / p.W;
	const uint f   = rem % p.W;
	out[gid] = in[(ulong(c) * ulong(p.T_enc) + ulong(t)) * ulong(p.W) + ulong(f)];
}

kernel void parakeet_scale_f32(device float               *x [[buffer(0)]],
			       constant ParakeetScaleParams &p [[buffer(1)]],
			       uint gid                       [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	x[gid] *= p.scale;
}

/* -------------------------------------------------------------------------- */
/* LayerNorm, SiLU, GLU, Depthwise Conv1d + SiLU, Scaled Residual Add         */
/* -------------------------------------------------------------------------- */

kernel void parakeet_layernorm_f32(device const float               *x   [[buffer(0)]],
				   device const float               *w   [[buffer(1)]],
				   device const float               *b   [[buffer(2)]],
				   device float                     *out [[buffer(3)]],
				   constant ParakeetLayerNormParams &p   [[buffer(4)]],
				   uint row                              [[threadgroup_position_in_grid]],
				   uint tid                              [[thread_index_in_threadgroup]],
				   uint sg                               [[simdgroup_index_in_threadgroup]],
				   uint lane                             [[thread_index_in_simdgroup]],
				   uint n_sg                             [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (row >= p.rows)
		return;

	device const float *xi = x + ulong(p.x_elem_offset) + ulong(row) * ulong(p.dim);
	device float       *yo = out + ulong(row) * ulong(p.dim);

	float s = 0.0f;
	for (uint i = tid; i < p.dim; i += PARAKEET_NORM_TG)
		s += xi[i];
	const float mean = parakeet_tg_sum(s, red, sg, lane, n_sg) / float(p.dim);

	float v = 0.0f;
	for (uint i = tid; i < p.dim; i += PARAKEET_NORM_TG) {
		const float d = xi[i] - mean;
		v = fma(d, d, v);
	}
	const float var = parakeet_tg_sum(v, red, sg, lane, n_sg) / float(p.dim);
	const float inv = rsqrt(var + p.eps);

	for (uint i = tid; i < p.dim; i += PARAKEET_NORM_TG)
		yo[i] = fma((xi[i] - mean) * inv, w[i], b[i]);
}

kernel void parakeet_silu_f32(device float              *x [[buffer(0)]],
			      constant ParakeetElemParams &p [[buffer(1)]],
			      uint gid                       [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	x[gid] = parakeet_silu_f32(x[gid]);
}

kernel void parakeet_glu_f32(device const float        *in  [[buffer(0)]],
			     device float              *out [[buffer(1)]],
			     constant ParakeetGluParams &p  [[buffer(2)]],
			     uint gid                       [[thread_position_in_grid]])
{
	const ulong total = ulong(p.rows) * ulong(p.dim);
	if (ulong(gid) >= total)
		return;
	const uint t = gid / p.dim;
	const uint c = gid % p.dim;
	device const float *row = in + ulong(t) * ulong(2u * p.dim);
	out[gid] = row[c] * parakeet_sigmoid_f32(row[p.dim + c]);
}

/*
 * Depthwise Conv1d with symmetric padding (K - 1) / 2 and folded BatchNorm + SiLU.
 *   in:  [T, channels] FP32
 *   w:   [channels, K] FP32
 *   b:   [channels] FP32
 *   out: [T, channels] FP32
 *   Grid: (ceil(channels/256), T, 1) threadgroups of (256, 1, 1)
 */
kernel void parakeet_dw_conv1d_silu_f32(device const float            *in  [[buffer(0)]],
					device const float            *w   [[buffer(1)]],
					device const float            *b   [[buffer(2)]],
					device float                  *out [[buffer(3)]],
					constant ParakeetDwConv1dParams &p [[buffer(4)]],
					uint2 gid                          [[thread_position_in_grid]])
{
	const uint c = gid.x;
	const uint t = gid.y;
	if (c >= p.channels || t >= p.T)
		return;

	const int pad = int((p.kernel_size - 1u) / 2u);
	device const float *wc = w + ulong(c) * ulong(p.kernel_size);
	float acc = b[c];
	for (uint k = 0u; k < p.kernel_size; k++) {
		const int src_t = int(t) + int(k) - pad;
		if (src_t >= 0 && src_t < int(p.T))
			acc = fma(in[ulong(src_t) * ulong(p.channels) + ulong(c)], wc[k], acc);
	}
	out[ulong(t) * ulong(p.channels) + ulong(c)] = parakeet_silu_f32(acc);
}

kernel void parakeet_scaled_res_add_f32(device const float                 *x [[buffer(0)]],
					device float                       *y [[buffer(1)]],
					constant ParakeetScaledResAddParams &p [[buffer(2)]],
					uint gid                              [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	y[gid] = fma(p.scale, x[gid], y[gid]);
}

/* -------------------------------------------------------------------------- */
/* GEMM (32x32x32 simdgroup_float8x8) & small-M GEMV (FP16 weights, FP32 acc) */
/* -------------------------------------------------------------------------- */

kernel void parakeet_gemm_f16_f32(device const float         *A    [[buffer(0)]],
				  device const half          *B    [[buffer(1)]],
				  device const float         *bias [[buffer(2)]],
				  device float               *C    [[buffer(3)]],
				  constant ParakeetGemmParams &p   [[buffer(4)]],
				  uint2 tg                         [[threadgroup_position_in_grid]],
				  uint  tid                        [[thread_index_in_threadgroup]],
				  uint  sg                         [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_A[PARAKEET_GEMM_TILE * PARAKEET_GEMM_TILE];
	threadgroup float sh_B[PARAKEET_GEMM_TILE * PARAKEET_GEMM_TILE];
	threadgroup float sh_C[PARAKEET_GEMM_TILE * PARAKEET_GEMM_TILE];

	const uint m0   = tg.y * PARAKEET_GEMM_TILE;
	const uint n0   = tg.x * PARAKEET_GEMM_TILE;
	const uint sg_m = sg >> 1;
	const uint sg_n = sg & 1u;

	simdgroup_float8x8 acc[2][2];
	for (uint i = 0u; i < 2u; i++)
		for (uint j = 0u; j < 2u; j++)
			acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

	device const float *A_base = A + ulong(p.a_elem_offset);
	for (uint k0 = 0u; k0 < p.K; k0 += PARAKEET_GEMM_TILE) {
		for (uint e = tid; e < PARAKEET_GEMM_TILE * PARAKEET_GEMM_TILE; e += 128u) {
			const uint rl = e >> 5;
			const uint kl = e & 31u;
			const uint gk = k0 + kl;
			const uint gm = m0 + rl;
			const uint gn = n0 + rl;
			sh_A[rl * PARAKEET_GEMM_TILE + kl] =
				(gm < p.M && gk < p.K) ? A_base[ulong(gm) * ulong(p.K) + ulong(gk)] : 0.0f;
			sh_B[kl * PARAKEET_GEMM_TILE + rl] =
				(gn < p.N && gk < p.K) ? float(B[ulong(gn) * ulong(p.K) + ulong(gk)]) : 0.0f;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		for (uint kk = 0u; kk < PARAKEET_GEMM_TILE / 8u; kk++) {
			simdgroup_float8x8 a[2];
			simdgroup_float8x8 b[2];
			for (uint i = 0u; i < 2u; i++)
				simdgroup_load(a[i],
					       sh_A + (sg_m * 16u + i * 8u) * PARAKEET_GEMM_TILE + kk * 8u,
					       PARAKEET_GEMM_TILE);
			for (uint j = 0u; j < 2u; j++)
				simdgroup_load(b[j],
					       sh_B + (kk * 8u) * PARAKEET_GEMM_TILE + sg_n * 16u + j * 8u,
					       PARAKEET_GEMM_TILE);
			for (uint i = 0u; i < 2u; i++)
				for (uint j = 0u; j < 2u; j++)
					simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	for (uint i = 0u; i < 2u; i++)
		for (uint j = 0u; j < 2u; j++)
			simdgroup_store(acc[i][j],
					sh_C + (sg_m * 16u + i * 8u) * PARAKEET_GEMM_TILE + sg_n * 16u + j * 8u,
					PARAKEET_GEMM_TILE);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint e = tid; e < PARAKEET_GEMM_TILE * PARAKEET_GEMM_TILE; e += 128u) {
		const uint ml = e >> 5;
		const uint nl = e & 31u;
		const uint gm = m0 + ml;
		const uint gn = n0 + nl;
		if (gm < p.M && gn < p.N) {
			float v = sh_C[e];
			if (p.has_bias != 0u)
				v += bias[gn];
			device float *dst = C + ulong(gm) * ulong(p.N) + ulong(gn);
			*dst = (p.add_residual != 0u) ? (*dst + v) : v;
		}
	}
}

/* Grid: (ceil(N / 4), M, 1) threadgroups of 128 threads (4 simdgroups). */
kernel void parakeet_gemv_f16_f32(device const float         *A    [[buffer(0)]],
				  device const half          *B    [[buffer(1)]],
				  device const float         *bias [[buffer(2)]],
				  device float               *C    [[buffer(3)]],
				  constant ParakeetGemmParams &p   [[buffer(4)]],
				  uint2 tg                         [[threadgroup_position_in_grid]],
				  uint  sg                         [[simdgroup_index_in_threadgroup]],
				  uint  lane                       [[thread_index_in_simdgroup]])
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
		device float *dst = C + ulong(m) * ulong(p.N) + ulong(n);
		*dst = (p.add_residual != 0u) ? (*dst + acc) : acc;
	}
}

/* -------------------------------------------------------------------------- */
/* Relative-position multi-head self-attention (online softmax)               */
/*   Grid: (n_heads, T, 1) threadgroups of 128 threads                        */
/* -------------------------------------------------------------------------- */

kernel void parakeet_rel_pos_attn_f32(device const float              *q          [[buffer(0)]],
				      device const float              *k          [[buffer(1)]],
				      device const float              *v          [[buffer(2)]],
				      device const float              *pos        [[buffer(3)]],
				      device const float              *pos_bias_u [[buffer(4)]],
				      device const float              *pos_bias_v [[buffer(5)]],
				      device float                    *out        [[buffer(6)]],
				      constant ParakeetRelPosAttnParams &p        [[buffer(7)]],
				      uint2 tgid                                  [[threadgroup_position_in_grid]],
				      uint  tid                                   [[thread_index_in_threadgroup]],
				      uint  sg                                    [[simdgroup_index_in_threadgroup]],
				      uint  lane                                  [[thread_index_in_simdgroup]],
				      uint  n_sg                                  [[simdgroups_per_threadgroup]])
{
	const uint head = tgid.x;
	const uint qrow = tgid.y;
	if (head >= p.n_heads || qrow >= p.T)
		return;

	const uint  D      = p.head_dim;
	const ulong stride = ulong(p.n_heads) * ulong(D);

	threadgroup float q_u_sh[PARAKEET_ATTN_MAX_HD];
	threadgroup float q_v_sh[PARAKEET_ATTN_MAX_HD];
	threadgroup float p_sh[PARAKEET_ATTN_TG];
	threadgroup float red[32];

	device const float *qh = q + ulong(qrow) * stride + ulong(head) * ulong(D);
	device const float *bu = pos_bias_u + ulong(head) * ulong(D);
	device const float *bv = pos_bias_v + ulong(head) * ulong(D);
	for (uint i = tid; i < D; i += PARAKEET_ATTN_TG) {
		const float qv = qh[i];
		q_u_sh[i] = qv + bu[i];
		q_v_sh[i] = qv + bv[i];
	}

	float acc[PARAKEET_ATTN_ACC];
	for (uint a = 0u; a < PARAKEET_ATTN_ACC; a++)
		acc[a] = 0.0f;
	float run_max = -INFINITY;
	float run_sum = 0.0f;

	for (uint t0 = 0u; t0 < p.T; t0 += PARAKEET_ATTN_TG) {
		threadgroup_barrier(mem_flags::mem_threadgroup);

		float s = -INFINITY;
		const uint kt = t0 + tid;
		if (kt < p.T) {
			device const float *kr = k + ulong(kt) * stride + ulong(head) * ulong(D);
			const uint p_idx = (p.T - 1u) + kt - qrow;
			device const float *pr = pos + ulong(p_idx) * stride + ulong(head) * ulong(D);
			float ac = 0.0f;
			float bd = 0.0f;
			for (uint i = 0u; i < D; i++) {
				ac = fma(q_u_sh[i], kr[i], ac);
				bd = fma(q_v_sh[i], pr[i], bd);
			}
			s = (ac + bd) * p.scale;
		}

		const float tile_max = parakeet_tg_max(s, red, sg, lane, n_sg);
		const float new_max  = (t0 == 0u) ? tile_max : max(run_max, tile_max);
		const float corr     = (t0 == 0u) ? 0.0f : precise::exp(run_max - new_max);
		const float pj       = (kt < p.T) ? precise::exp(s - new_max) : 0.0f;
		p_sh[tid] = pj;
		const float tile_sum = parakeet_tg_sum(pj, red, sg, lane, n_sg);
		run_sum = (t0 == 0u) ? tile_sum : (run_sum * corr + tile_sum);
		run_max = new_max;

		const uint n_valid = min(PARAKEET_ATTN_TG, p.T - t0);
		for (uint a = 0u; a < PARAKEET_ATTN_ACC; a++) {
			const uint d = tid + a * PARAKEET_ATTN_TG;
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
	for (uint a = 0u; a < PARAKEET_ATTN_ACC; a++) {
		const uint d = tid + a * PARAKEET_ATTN_TG;
		if (d < D)
			oh[d] = acc[a] * inv;
	}
}

/* -------------------------------------------------------------------------- */
/* LSTM prediction step & Joint ReLU                                          */
/* -------------------------------------------------------------------------- */

/*
 * Single-token LSTM gate update ([i, f, g, o] layout).
 *   gates:  [4 * H] FP32
 *   c:      [H] FP32 (updated in-place)
 *   h:      [H] FP32 (updated in-place)
 *   out_in: [H] FP32 (written with h_new for next layer / output)
 */
kernel void parakeet_lstm_step_f32(device const float           *gates  [[buffer(0)]],
				   device float                 *c      [[buffer(1)]],
				   device float                 *h      [[buffer(2)]],
				   device float                 *out_in [[buffer(3)]],
				   constant ParakeetLstmStepParams &p   [[buffer(4)]],
				   uint gid                             [[thread_position_in_grid]])
{
	const uint H = p.hidden_size;
	if (gid >= H)
		return;
	const float ig = parakeet_sigmoid_f32(gates[gid]);
	const float fg = parakeet_sigmoid_f32(gates[H + gid]);
	const float gg = parakeet_tanh_f32(gates[2u * H + gid]);
	const float og = parakeet_sigmoid_f32(gates[3u * H + gid]);
	const float c_new = fma(fg, c[gid], ig * gg);
	const float h_new = og * parakeet_tanh_f32(c_new);
	c[gid] = c_new;
	h[gid] = h_new;
	out_in[gid] = h_new;
}

kernel void parakeet_joint_relu_f32(device const float            *enc_proj  [[buffer(0)]],
				    device const float            *pred_proj [[buffer(1)]],
				    device float                  *out       [[buffer(2)]],
				    constant ParakeetJointReluParams &p      [[buffer(3)]],
				    uint gid                                 [[thread_position_in_grid]])
{
	if (gid >= p.dim)
		return;
	const float s = enc_proj[ulong(p.enc_elem_offset) + ulong(gid)] + pred_proj[gid];
	out[gid] = (s > 0.0f) ? s : 0.0f;
}

#endif /* CINDER_METAL_PARAKEET_OPS_METAL */
