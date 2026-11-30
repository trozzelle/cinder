/*
 * Cinder Stage 2b.1: engine/kernels/metal_ops.metal
 *
 * Apple Silicon Metal 4 MSL compute kernels matching the exact numerical
 * contract of CpuRefBackend across:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 (hybrid Gated DeltaNet linear + gated full attention)
 *   - GGML types: F32 (0), F16 (1), Q8_0 (8), Q4_K (12), Q6_K (14), BF16 (30)
 */

#include <metal_stdlib>
using namespace metal;

/* -------------------------------------------------------------------------- */
/* Parameter structs (exact ABI shared with engine/backend_metal.mm)          */
/* -------------------------------------------------------------------------- */

struct EmbedParams {
	uint n_tokens;
	uint d_model;
	uint row_bytes;
	uint ggml_type;
};

struct RmsNormParams {
	uint  n_rows;
	uint  dim;
	float eps;
	uint  x_elem_offset;
};

struct MatmulParams {
	uint n_tokens;
	uint K;
	uint R;
	uint row_bytes;
	uint has_bias;
};

struct SplitQGateParams {
	uint n_tokens;
	uint n_heads;
	uint head_dim;
};

struct RopeParams {
	uint  n_tokens;
	uint  n_heads;
	uint  head_dim;
	uint  rotary_dim;
	uint  pos;
	float rope_theta;
	uint  rope_neox;
};

struct KvWriteParams {
	uint n_tokens;
	uint n_kv_heads;
	uint head_dim;
	uint pos;
};

struct AttnParams {
	uint  n_tokens;
	uint  n_heads;
	uint  n_kv_heads;
	uint  head_dim;
	uint  pos;
	uint  has_output_gate;
	float scale;
};

struct ElemParams {
	uint count;
};

struct Conv1dParams {
	uint n_tokens;
	uint qkv_dim;
	uint conv_k;
};

struct DeltaNetParams {
	uint  n_tokens;
	uint  qkv_dim;
	uint  inner_dim;
	uint  k_heads;
	uint  v_heads;
	uint  k_dim;
	uint  v_dim;
	float rms_eps;
};

struct CastWireParams {
	ulong half_offset;
	uint  count;
	uint  pad;
};

/* -------------------------------------------------------------------------- */
/* Math & GGML block helpers                                                  */
/* -------------------------------------------------------------------------- */

constant uint GGML_F32  = 0u;
constant uint GGML_F16  = 1u;
constant uint GGML_Q8_0 = 8u;
constant uint GGML_Q4_K = 12u;
constant uint GGML_Q5_K = 13u;
constant uint GGML_Q6_K = 14u;
constant uint GGML_BF16 = 30u;

inline float read_f16_le(device const uchar *p)
{
	ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
	return float(as_type<half>(bits));
}

inline float read_bf16_le(device const uchar *p)
{
	ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
	return as_type<float>(uint(bits) << 16);
}

inline void get_scale_min_k4(uint j, device const uchar *q, thread uchar &d, thread uchar &m)
{
	if (j < 4u) {
		d = q[j] & 63u;
		m = q[j + 4u] & 63u;
	} else {
		d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4);
		m = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
	}
}

inline float silu_f32(float x)
{
	return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f32(float x)
{
	if (x > 20.0f)
		return x;
	if (x < -20.0f)
		return exp(x);
	return log(1.0f + exp(x));
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup: dequantize token_embd rows into FP32 [n_tokens, d_model]  */
/*    Grid: (n_tokens, 1, 1) threadgroups, 256 threads per threadgroup        */
/* -------------------------------------------------------------------------- */

kernel void embed_lookup(device const uchar  *emb_w     [[buffer(0)]],
			 device const int    *token_ids [[buffer(1)]],
			 device float        *out       [[buffer(2)]],
			 constant EmbedParams &p        [[buffer(3)]],
			 uint tgid                      [[threadgroup_position_in_grid]],
			 uint tid                       [[thread_index_in_threadgroup]],
			 uint tg_size                   [[threads_per_threadgroup]],
			 uint sg                        [[simdgroup_index_in_threadgroup]],
			 uint lane                      [[thread_index_in_simdgroup]],
			 uint n_sg                      [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_tokens)
		return;

	const uint tok = uint(token_ids[tgid]);
	device const uchar *row = emb_w + ulong(tok) * ulong(p.row_bytes);
	device float *dst = out + ulong(tgid) * ulong(p.d_model);
	const uint d = p.d_model;

	switch (p.ggml_type) {
	case GGML_F32: {
		device const float *src = (device const float *)row;
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = src[i];
		return;
	}
	case GGML_F16: {
		device const half *src = (device const half *)row;
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = float(src[i]);
		return;
	}
	case GGML_BF16: {
		device const ushort *src = (device const ushort *)row;
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = as_type<float>(uint(src[i]) << 16);
		return;
	}
	case GGML_Q8_0: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			device const uchar *blk = row + ulong(b) * 34ul;
			const float sc = read_f16_le(blk);
			const int q = int(as_type<char>(blk[2u + lane]));
			dst[b * 32u + lane] = sc * float(q);
		}
		return;
	}
	case GGML_Q4_K: {
		const uint nb = d >> 8;
		const uint total_groups = nb * 4u;
		for (uint gj = sg; gj < total_groups; gj += n_sg) {
			const uint b = gj >> 2;
			const uint j = gj & 3u;
			device const uchar *blk = row + ulong(b) * 144ul;
			const float sc = read_f16_le(blk);
			const float dm = read_f16_le(blk + 2u);
			device const uchar *scales = blk + 4u;
			device const uchar *qs = blk + 16u;

			uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * float(sc0);
			const float min1 = dm * float(m0);
			const float d2   = sc * float(sc1);
			const float min2 = dm * float(m1);

			const uchar q = qs[j * 32u + lane];
			const uint base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * float(q & 0x0Fu) - min1;
			dst[base + 32u + lane] = d2 * float(q >> 4)    - min2;
		}
		return;
	}
	case GGML_Q5_K: {
		const uint nb = d >> 8;
		const uint total_groups = nb * 4u;
		for (uint gj = sg; gj < total_groups; gj += n_sg) {
			const uint b = gj >> 2;
			const uint j = gj & 3u;
			device const uchar *blk = row + ulong(b) * 176ul;
			const float sc = read_f16_le(blk);
			const float dm = read_f16_le(blk + 2u);
			device const uchar *scales = blk + 4u;
			device const uchar *qh     = blk + 16u;
			device const uchar *qs     = blk + 48u;

			uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * float(sc0);
			const float min1 = dm * float(m0);
			const float d2   = sc * float(sc1);
			const float min2 = dm * float(m1);

			const uchar q   = qs[j * 32u + lane];
			const uchar qhb = qh[lane];
			const uchar u1  = uchar(1u << (2u * j));
			const uchar u2  = uchar(2u << (2u * j));
			const uint q1   = uint(q & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint q2   = uint(q >> 4)    + ((qhb & u2) ? 16u : 0u);
			const uint base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * float(q1) - min1;
			dst[base + 32u + lane] = d2 * float(q2) - min2;
		}
		return;
	}
	case GGML_Q6_K: {
		const uint nb = d >> 8;
		const uint total_halves = nb * 2u;
		const uint is = lane >> 4;
		for (uint hn = sg; hn < total_halves; hn += n_sg) {
			const uint b = hn >> 1;
			const uint n = hn & 1u;
			device const uchar *blk = row + ulong(b) * 210ul;
			device const uchar *qlp = blk + n * 64u;
			device const uchar *qhp = blk + 128u + n * 32u;
			device const char  *scp = (device const char *)(blk + 192u + n * 8u);
			const float sc = read_f16_le(blk + 208u);

			const uchar ql0 = qlp[lane];
			const uchar ql1 = qlp[lane + 32u];
			const uchar qhv = qhp[lane];

			const int q1 = int((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int q2 = int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int q3 = int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int q4 = int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const uint base = b * 256u + n * 128u;
			dst[base + lane +  0u] = sc * float(scp[is + 0u]) * float(q1);
			dst[base + lane + 32u] = sc * float(scp[is + 2u]) * float(q2);
			dst[base + lane + 64u] = sc * float(scp[is + 4u]) * float(q3);
			dst[base + lane + 96u] = sc * float(scp[is + 6u]) * float(q4);
		}
		return;
	}
	default:
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. rmsnorm: per-row RMSNorm (supports in-place and x_elem_offset)          */
/*    Grid: (n_rows, 1, 1) threadgroups, <= 256 threads per threadgroup       */
/* -------------------------------------------------------------------------- */

kernel void rmsnorm(device const float    *x   [[buffer(0)]],
		    device const float    *w   [[buffer(1)]],
		    device float          *out [[buffer(2)]],
		    constant RmsNormParams &p  [[buffer(3)]],
		    uint tgid                  [[threadgroup_position_in_grid]],
		    uint tid                   [[thread_index_in_threadgroup]],
		    uint tg_size               [[threads_per_threadgroup]],
		    uint sg                    [[simdgroup_index_in_threadgroup]],
		    uint lane                  [[thread_index_in_simdgroup]],
		    uint n_sg                  [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_rows)
		return;

	device const float *xr = x + ulong(p.x_elem_offset) + ulong(tgid) * ulong(p.dim);
	device float *yr = out + ulong(tgid) * ulong(p.dim);

	float ss = 0.0f;
	for (uint i = tid; i < p.dim; i += tg_size) {
		float v = xr[i];
		ss += v * v;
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
			tg_sum[0] = rsqrt(val / float(p.dim) + p.eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float inv = tg_sum[0];
	for (uint i = tid; i < p.dim; i += tg_size)
		yr[i] = xr[i] * inv * w[i];
}

/* -------------------------------------------------------------------------- */
/* 3. Specialized quantized matrix multiplication kernels                     */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1) TGs, 128 threads (4 simdgrps)*/
/*    Uses 4 scalar register accumulators (no stack spill in MSL) to load &   */
/*    dequantize each weight block ONCE across up to 4 tokens!                */
/* -------------------------------------------------------------------------- */

constant uint MATMUL_TILE_T = 4u;

kernel void matmul_f32(device const float   *X    [[buffer(0)]],
		       device const uchar   *W    [[buffer(1)]],
		       device const float   *bias [[buffer(2)]],
		       device float         *Y    [[buffer(3)]],
		       constant MatmulParams &p   [[buffer(4)]],
		       uint2 tgid                 [[threadgroup_position_in_grid]],
		       uint  sg                   [[simdgroup_index_in_threadgroup]],
		       uint  lane                 [[thread_index_in_simdgroup]],
		       uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const float *wr = (device const float *)(W + ulong(r) * ulong(p.row_bytes));

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint i = lane; i < p.K; i += 32u)
			sum += x0[i] * wr[i];
		float total = simd_sum(sum);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint i = lane; i < p.K; i += 32u) {
		const float wv = wr[i];
		s0 += x0[i] * wv;
		s1 += x1[i] * wv;
		s2 += x2[i] * wv;
		s3 += x3[i] * wv;
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_f16(device const float   *X    [[buffer(0)]],
		       device const uchar   *W    [[buffer(1)]],
		       device const float   *bias [[buffer(2)]],
		       device float         *Y    [[buffer(3)]],
		       constant MatmulParams &p   [[buffer(4)]],
		       uint2 tgid                 [[threadgroup_position_in_grid]],
		       uint  sg                   [[simdgroup_index_in_threadgroup]],
		       uint  lane                 [[thread_index_in_simdgroup]],
		       uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const half  *wr = (device const half *)(W + ulong(r) * ulong(p.row_bytes));

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint i = lane; i < p.K; i += 32u)
			sum += x0[i] * float(wr[i]);
		float total = simd_sum(sum);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint i = lane; i < p.K; i += 32u) {
		const float wv = float(wr[i]);
		s0 += x0[i] * wv;
		s1 += x1[i] * wv;
		s2 += x2[i] * wv;
		s3 += x3[i] * wv;
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_bf16(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float  *x0 = X + ulong(t0) * K;
	device const float  *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float  *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float  *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const ushort *wr = (device const ushort *)(W + ulong(r) * ulong(p.row_bytes));

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint i = lane; i < p.K; i += 32u)
			sum += x0[i] * as_type<float>(uint(wr[i]) << 16);
		float total = simd_sum(sum);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint i = lane; i < p.K; i += 32u) {
		const float wv = as_type<float>(uint(wr[i]) << 16);
		s0 += x0[i] * wv;
		s1 += x1[i] * wv;
		s2 += x2[i] * wv;
		s3 += x3[i] * wv;
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q8_0(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);
	const uint nb = p.K >> 5;

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint b = 0u; b < nb; b++) {
			device const uchar *blk = wr + ulong(b) * 34ul;
			const float d = read_f16_le(blk);
			const int q = int(as_type<char>(blk[2u + lane]));
			sum += d * (x0[b * 32u + lane] * float(q));
		}
		float total = simd_sum(sum);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 34ul;
		const float wv = read_f16_le(blk) * float(int(as_type<char>(blk[2u + lane])));
		const uint idx = b * 32u + lane;
		s0 += x0[idx] * wv;
		s1 += x1[idx] * wv;
		s2 += x2[idx] * wv;
		s3 += x3[idx] * wv;
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q4_k(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);
	const uint nb = p.K >> 8;

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint b = 0u; b < nb; b++) {
			device const uchar *blk = wr + ulong(b) * 144ul;
			const float d    = read_f16_le(blk);
			const float dmin = read_f16_le(blk + 2u);
			device const uchar *scales = blk + 4u;
			device const uchar *qs     = blk + 16u;
			device const float *xb     = x0 + ulong(b) * 256ul;

			for (uint j = 0u; j < 4u; j++) {
				uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2u * j,      scales, sc0, m0);
				get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

				const float d1   = d * float(sc0);
				const float min1 = dmin * float(m0);
				const float d2   = d * float(sc1);
				const float min2 = dmin * float(m1);

				const uchar qbyte = qs[j * 32u + lane];
				const float v0 = xb[j * 64u + lane];
				const float v1 = xb[j * 64u + 32u + lane];
				sum += v0 * (d1 * float(qbyte & 0x0Fu) - min1);
				sum += v1 * (d2 * float(qbyte >> 4)    - min2);
			}
		}
		float total = simd_sum(sum);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 144ul;
		const float d    = read_f16_le(blk);
		const float dmin = read_f16_le(blk + 2u);
		device const uchar *scales = blk + 4u;
		device const uchar *qs     = blk + 16u;
		const ulong b_off = ulong(b) * 256ul;

		for (uint j = 0u; j < 4u; j++) {
			uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uchar qbyte = qs[j * 32u + lane];
			const float w0 = (d * float(sc0)) * float(qbyte & 0x0Fu) - (dmin * float(m0));
			const float w1 = (d * float(sc1)) * float(qbyte >> 4)    - (dmin * float(m1));
			const ulong idx0 = b_off + j * 64u + lane;
			const ulong idx1 = idx0 + 32ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q5_k(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);
	const uint nb = p.K >> 8;

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint b = 0u; b < nb; b++) {
			device const uchar *blk    = wr + ulong(b) * 176ul;
			const float d              = read_f16_le(blk);
			const float dmin           = read_f16_le(blk + 2u);
			device const uchar *scales = blk + 4u;
			device const uchar *qh     = blk + 16u;
			device const uchar *qs     = blk + 48u;
			device const float *xb     = x0 + ulong(b) * 256ul;
			const uchar qhb            = qh[lane];

			uchar u1 = 1u;
			uchar u2 = 2u;
			for (uint j = 0u; j < 4u; j++) {
				uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2u * j,      scales, sc0, m0);
				get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

				const float d1   = d * float(sc0);
				const float min1 = dmin * float(m0);
				const float d2   = d * float(sc1);
				const float min2 = dmin * float(m1);

				const uchar qbyte = qs[j * 32u + lane];
				const uint q1 = uint(qbyte & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
				const uint q2 = uint(qbyte >> 4)    + ((qhb & u2) ? 16u : 0u);
				const float v0 = xb[j * 64u + lane];
				const float v1 = xb[j * 64u + 32u + lane];
				sum += v0 * (d1 * float(q1) - min1);
				sum += v1 * (d2 * float(q2) - min2);
				u1 <<= 2;
				u2 <<= 2;
			}
		}
		float total = simd_sum(sum);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk    = wr + ulong(b) * 176ul;
		const float d              = read_f16_le(blk);
		const float dmin           = read_f16_le(blk + 2u);
		device const uchar *scales = blk + 4u;
		device const uchar *qh     = blk + 16u;
		device const uchar *qs     = blk + 48u;
		const ulong b_off = ulong(b) * 256ul;
		const uchar qhb   = qh[lane];

		uchar u1 = 1u;
		uchar u2 = 2u;
		for (uint j = 0u; j < 4u; j++) {
			uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uchar qbyte = qs[j * 32u + lane];
			const uint q1 = uint(qbyte & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint q2 = uint(qbyte >> 4)    + ((qhb & u2) ? 16u : 0u);
			const float w0 = (d * float(sc0)) * float(q1) - (dmin * float(m0));
			const float w1 = (d * float(sc1)) * float(q2) - (dmin * float(m1));
			const ulong idx0 = b_off + j * 64u + lane;
			const ulong idx1 = idx0 + 32ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
			u1 <<= 2;
			u2 <<= 2;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q6_k(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);
	const uint nb = p.K >> 8;
	const uint is = lane >> 4;

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint b = 0u; b < nb; b++) {
			device const uchar *blk = wr + ulong(b) * 210ul;
			device const uchar *ql  = blk;
			device const uchar *qh  = blk + 128u;
			device const char  *sc  = (device const char *)(blk + 192u);
			const float d = read_f16_le(blk + 208u);
			device const float *xb  = x0 + ulong(b) * 256ul;

			for (uint n = 0u; n < 2u; n++) {
				device const uchar *qlp = ql + n * 64u;
				device const uchar *qhp = qh + n * 32u;
				device const char  *scp = sc + n * 8u;
				device const float *xn  = xb + n * 128u;

				const uchar ql0 = qlp[lane];
				const uchar ql1 = qlp[lane + 32u];
				const uchar qhv = qhp[lane];

				const int q1 = int((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
				const int q2 = int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
				const int q3 = int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
				const int q4 = int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

				sum += xn[lane +  0u] * (d * float(scp[is + 0u]) * float(q1));
				sum += xn[lane + 32u] * (d * float(scp[is + 2u]) * float(q2));
				sum += xn[lane + 64u] * (d * float(scp[is + 4u]) * float(q3));
				sum += xn[lane + 96u] * (d * float(scp[is + 6u]) * float(q4));
			}
		}
		float total = simd_sum(sum);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 210ul;
		device const uchar *ql  = blk;
		device const uchar *qh  = blk + 128u;
		device const char  *sc  = (device const char *)(blk + 192u);
		const float d = read_f16_le(blk + 208u);
		const ulong b_off = ulong(b) * 256ul;

		for (uint n = 0u; n < 2u; n++) {
			device const uchar *qlp = ql + n * 64u;
			device const uchar *qhp = qh + n * 32u;
			device const char  *scp = sc + n * 8u;

			const uchar ql0 = qlp[lane];
			const uchar ql1 = qlp[lane + 32u];
			const uchar qhv = qhp[lane];

			const int q1 = int((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int q2 = int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int q3 = int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int q4 = int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const float w0 = d * float(scp[is + 0u]) * float(q1);
			const float w1 = d * float(scp[is + 2u]) * float(q2);
			const float w2 = d * float(scp[is + 4u]) * float(q3);
			const float w3 = d * float(scp[is + 6u]) * float(q4);
			const ulong base = b_off + n * 128ul + lane;
			s0 += x0[base + 0ul] * w0 + x0[base + 32ul] * w1 + x0[base + 64ul] * w2 + x0[base + 96ul] * w3;
			s1 += x1[base + 0ul] * w0 + x1[base + 32ul] * w1 + x1[base + 64ul] * w2 + x1[base + 96ul] * w3;
			s2 += x2[base + 0ul] * w0 + x2[base + 32ul] * w1 + x2[base + 64ul] * w2 + x2[base + 96ul] * w3;
			s3 += x3[base + 0ul] * w0 + x3[base + 32ul] * w1 + x3[base + 64ul] * w2 + x3[base + 96ul] * w3;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 4. Full-attention prep: split_q_gate, rope_apply, kv_cache_write           */
/* -------------------------------------------------------------------------- */

kernel void split_q_gate(device const float       *q_raw    [[buffer(0)]],
			 device float             *q_out    [[buffer(1)]],
			 device float             *gate_out [[buffer(2)]],
			 constant SplitQGateParams &p       [[buffer(3)]],
			 uint gid                           [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.n_heads * p.head_dim;
	if (gid >= total)
		return;

	const uint hd = p.head_dim;
	const uint head_idx = gid / hd;
	const uint d = gid % hd;
	const ulong src_base = ulong(head_idx) * ulong(2u * hd);
	q_out[gid]    = q_raw[src_base + d];
	gate_out[gid] = q_raw[src_base + hd + d];
}

kernel void rope_apply(device float       *vec [[buffer(0)]],
		       constant RopeParams &p  [[buffer(1)]],
		       uint gid                [[thread_position_in_grid]])
{
	const uint half_r = p.rotary_dim >> 1;
	const uint total = p.n_tokens * p.n_heads * half_r;
	if (gid >= total)
		return;

	const uint i  = gid % half_r;
	const uint th = gid / half_r;
	const uint t  = th / p.n_heads;
	const uint h  = th % p.n_heads;

	const float freq = 1.0f / pow(p.rope_theta, 2.0f * float(i) / float(p.rotary_dim));
	const float ang  = float(p.pos + t) * freq;
	const float c    = cos(ang);
	const float s    = sin(ang);

	const ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
	const uint idx0  = (p.rope_neox != 0u) ? i : (2u * i);
	const uint idx1  = (p.rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

kernel void kv_cache_write(device const float    *k_in    [[buffer(0)]],
			   device const float    *v_in    [[buffer(1)]],
			   device half           *k_cache [[buffer(2)]],
			   device half           *v_cache [[buffer(3)]],
			   constant KvWriteParams &p      [[buffer(4)]],
			   uint gid                       [[thread_position_in_grid]])
{
	const uint stride = p.n_kv_heads * p.head_dim;
	const uint total  = p.n_tokens * stride;
	if (gid >= total)
		return;

	const uint t   = gid / stride;
	const uint rem = gid % stride;
	const ulong dst = ulong(p.pos + t) * ulong(stride) + ulong(rem);
	k_cache[dst] = half(k_in[gid]);
	v_cache[dst] = half(v_in[gid]);
}

/* -------------------------------------------------------------------------- */
/* 5. gqa_attention: causal GQA over FP16 KV cache + optional sigmoid(gate)   */
/*    Grid: (n_heads, n_tokens, 1) threadgroups, 128 threads (4 simdgroups)   */
/*    Dynamic threadgroup(0): 4 * head_dim * sizeof(float)                    */
/* -------------------------------------------------------------------------- */

kernel void gqa_attention(device const float *q       [[buffer(0)]],
			  device const half  *k_cache [[buffer(1)]],
			  device const half  *v_cache [[buffer(2)]],
			  device const float *gate    [[buffer(3)]],
			  device float       *out     [[buffer(4)]],
			  constant AttnParams &p      [[buffer(5)]],
			  threadgroup float  *tg_o    [[threadgroup(0)]],
			  uint2 tgid                  [[threadgroup_position_in_grid]],
			  uint  tid                   [[thread_index_in_threadgroup]],
			  uint2 tg_size2              [[threads_per_threadgroup]],
			  uint  sg                    [[simdgroup_index_in_threadgroup]],
			  uint  lane                  [[thread_index_in_simdgroup]],
			  uint  n_sg                  [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_tokens)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;

	const uint hd        = p.head_dim;
	const uint seq_len   = p.pos + t + 1u;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base    = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	const ulong kv_stride = ulong(p.n_kv_heads) * ulong(hd);
	const ulong kvh_off   = ulong(kvh) * ulong(hd);
	device const float *qh = q + q_base;

	threadgroup float *my_o = tg_o + sg * hd;
	for (uint i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	for (uint s = sg; s < seq_len; s += n_sg) {
		device const half *ks = k_cache + ulong(s) * kv_stride + kvh_off;
		device const half *vs = v_cache + ulong(s) * kv_stride + kvh_off;

		float dot = 0.0f;
		for (uint i = lane; i < hd; i += 32u)
			dot += qh[i] * float(ks[i]);
		const float sc = simd_sum(dot) * p.scale;

		const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
		const float w     = exp(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint i = lane; i < hd; i += 32u)
			my_o[i] = my_o[i] * alpha + w * float(vs[i]);
	}

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc += tg_o[k * hd + i] * sg_scale[k];
		float val = acc * inv_l;
		if (p.has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

/* -------------------------------------------------------------------------- */
/* 6 & 7. swiglu_mul and add_residual                                         */
/* -------------------------------------------------------------------------- */

kernel void swiglu_mul(device const float *gate [[buffer(0)]],
		       device const float *up   [[buffer(1)]],
		       device float       *out  [[buffer(2)]],
		       constant ElemParams &p   [[buffer(3)]],
		       uint gid                 [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	out[gid] = silu_f32(gate[gid]) * up[gid];
}

kernel void add_residual(device float       *h [[buffer(0)]],
			 device const float *x [[buffer(1)]],
			 constant ElemParams &p [[buffer(2)]],
			 uint gid               [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	h[gid] += x[gid];
}

/* -------------------------------------------------------------------------- */
/* 8. deltanet_conv1d_silu: causal depthwise conv1d + rolling state + SiLU    */
/*    Grid: 1D over c in [0, qkv_dim)                                         */
/* -------------------------------------------------------------------------- */

kernel void deltanet_conv1d_silu(device const float  *qkv_in     [[buffer(0)]],
				 device const float  *conv_w     [[buffer(1)]],
				 device float        *conv_state [[buffer(2)]],
				 device float        *qkv_out    [[buffer(3)]],
				 constant Conv1dParams &p        [[buffer(4)]],
				 uint c                          [[thread_position_in_grid]])
{
	if (c >= p.qkv_dim)
		return;

	const uint conv_k    = p.conv_k;
	const uint conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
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
			const float acc = s0 * w0 + s1 * w1 + s2 * w2 + x_cur * w3;
			s0 = s1;
			s1 = s2;
			s2 = x_cur;
			qkv_out[idx] = silu_f32(acc);
		}
		cs[0] = s0;
		cs[1] = s1;
		cs[2] = s2;
		return;
	}

	device float *cs = conv_state + ulong(c) * ulong(conv_hist);
	for (uint t = 0u; t < p.n_tokens; t++) {
		const ulong idx = ulong(t) * ulong(p.qkv_dim) + ulong(c);
		const float x_cur = qkv_in[idx];
		float acc = 0.0f;
		if (conv_hist > 0u) {
			for (uint m = 0u; m < conv_hist; m++)
				acc += cs[m] * wc[m];
			acc += x_cur * wc[conv_hist];
			for (uint m = 0u; m + 1u < conv_hist; m++)
				cs[m] = cs[m + 1u];
			cs[conv_hist - 1u] = x_cur;
		} else {
			acc = x_cur * wc[0];
		}
		qkv_out[idx] = silu_f32(acc);
	}
}

/* -------------------------------------------------------------------------- */
/* 9. deltanet_recurrence_norm: exact Qwen3.5/3.6 Gated DeltaNet recurrence   */
/*    Grid: (v_heads, 1, 1) threadgroups, 128 threads per threadgroup         */
/*    Dynamic threadgroup(0): (2 * k_dim + v_dim) * sizeof(float)             */
/* -------------------------------------------------------------------------- */

kernel void deltanet_recurrence_norm(device const float    *qkv_conv    [[buffer(0)]],
				     device const float    *z_all       [[buffer(1)]],
				     device const float    *a_all       [[buffer(2)]],
				     device const float    *b_all       [[buffer(3)]],
				     device const float    *ssm_dt_bias [[buffer(4)]],
				     device const float    *ssm_a       [[buffer(5)]],
				     device const float    *ssm_norm_w  [[buffer(6)]],
				     device float          *delta_s     [[buffer(7)]],
				     device float          *y_out       [[buffer(8)]],
				     constant DeltaNetParams &p         [[buffer(9)]],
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

	threadgroup float *q_sh = tg_mem;
	threadgroup float *k_sh = tg_mem + p.k_dim;
	threadgroup float *y_sh = tg_mem + 2u * p.k_dim;
	threadgroup float tg_red0[32];
	threadgroup float tg_red1[32];

	const uint qk_total = p.k_heads * p.k_dim;
	/* Matches ggml_gated_delta_net cyclic head mapping (iq1 = iv1 % neq1). */
	const uint kh       = (p.k_heads > 0u) ? (vh % p.k_heads) : 0u;
	const float q_scale = rsqrt(float(p.k_dim));
	const ulong s_base  = ulong(vh) * ulong(p.k_dim) * ulong(p.v_dim);

	for (uint t = 0u; t < p.n_tokens; t++) {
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
			q_ss += qv * qv;
			k_ss += kv * kv;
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

		/* 3. State decay, prediction, rank-1 delta update, and Q readout */
		float y_ss = 0.0f;
		for (uint j = tid; j < p.v_dim; j += tg_size) {
			float pred = 0.0f;
			for (uint i = 0u; i < p.k_dim; i++) {
				const ulong s_idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
				const float s_val = delta_s[s_idx] * decay;
				pred += s_val * k_sh[i];
			}
			const float delta = beta * (vh_in[j] - pred);
			float y_val = 0.0f;
			for (uint i = 0u; i < p.k_dim; i++) {
				const ulong s_idx = s_base + ulong(i) * ulong(p.v_dim) + ulong(j);
				const float s_new = delta_s[s_idx] * decay + k_sh[i] * delta;
				delta_s[s_idx] = s_new;
				y_val += s_new * q_sh[i];
			}
			y_sh[j] = y_val;
			y_ss += y_val * y_val;
		}

		/* 4. Per-head RMSNorm with ssm_norm_w and SiLU(z) gating */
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
			y_out[out_base + j] = y_sh[j] * y_inv * ssm_norm_w[j] * silu_f32(z_val);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

/* -------------------------------------------------------------------------- */
/* 10. Zero-copy wire conversion directly against shared Stage 2a MTLBuffer   */
/* -------------------------------------------------------------------------- */

kernel void pack_fp32_to_fp16(device const float    *src [[buffer(0)]],
			      device half           *dst [[buffer(1)]],
			      constant CastWireParams &p [[buffer(2)]],
			      uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[p.half_offset + ulong(gid)] = half(src[gid]);
}

kernel void unpack_fp16_to_fp32(device const half     *src [[buffer(0)]],
				device float          *dst [[buffer(1)]],
				constant CastWireParams &p [[buffer(2)]],
				uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] = float(src[p.half_offset + ulong(gid)]);
}
