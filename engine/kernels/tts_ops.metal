/*
 * Cinder: engine/kernels/tts_ops.metal
 *
 * Qwen3-TTS 12 Hz Metal 4 MSL compute kernels for MetalTtsBackend:
 *   - Talker & CodePredictor (FP16 weights, FP32 KV cache & activations):
 *       tts_rmsnorm_f32, tts_qk_norm_rope_f32, tts_gemm_f16, tts_gemv_f16,
 *       tts_swiglu_f32, tts_gqa_attn_f32
 *   - 12 Hz Speech Tokenizer Decoder (FP32 weights & activations for < 5e-4 PCM parity):
 *       tts_rvq_lookup_f32, tts_transpose_f32, tts_gemm_f32, tts_gemv_f32,
 *       tts_layer_scale_add_f32, tts_causal_conv1d_f32, tts_causal_conv_transpose1d_f32,
 *       tts_snake_beta_f32, tts_layernorm_f32, tts_gelu_exact_f32,
 *       tts_gamma_res_add_f32, tts_res_add_f32, tts_clamp_f32
 *   - Base Voice Cloning Encoders (ECAPA-TDNN + Mimi 12 Hz encoder, FP32):
 *       tts_conv1d_reflect_f32, tts_vec_add_f32, tts_channel_mean_f32,
 *       tts_se_gate_res_f32, tts_asp_stats_cat_f32, tts_asp_pool_f32,
 *       tts_elu_f32, tts_mimi_causal_conv1d_f32, tts_rope_neox_f32,
 *       tts_rvq_nearest_l2_f32
 *
 * Included by metal_ops.metal; uses metal_common.metal primitives and zero atomics.
 */
#ifndef CINDER_METAL_TTS_OPS_METAL
#define CINDER_METAL_TTS_OPS_METAL

constant uint TTS_GEMM_TILE   = 32u;
constant uint TTS_NORM_TG     = 256u;
constant uint TTS_ROPE_TG     = 128u;
constant uint TTS_ROPE_MAX_HD = 512u;
constant uint TTS_ATTN_TG     = 128u;
constant uint TTS_ATTN_MAX_HD = 512u;
constant uint TTS_ATTN_ACC    = TTS_ATTN_MAX_HD / TTS_ATTN_TG;

struct TtsRmsNormParams {
	uint  rows;
	uint  dim;
	uint  x_elem_offset;
	float eps;
};

struct TtsQkNormRopeParams {
	uint  n_tokens;
	uint  start_pos;
	uint  n_heads;
	uint  n_kv_heads;
	uint  head_dim;
	uint  interleaved;
	uint  has_q_norm;
	uint  has_k_norm;
	float eps;
	uint  pad0;
	uint  pad1;
	uint  pad2;
};

struct TtsGemmParams {
	uint M;
	uint N;
	uint K;
	uint has_bias;
	uint add_residual;
	uint a_elem_offset;
	uint pad0;
	uint pad1;
};

struct TtsElemParams {
	uint count;
	uint pad0;
	uint pad1;
	uint pad2;
};

struct TtsGqaAttnParams {
	uint  n_tokens;
	uint  start_pos;
	uint  kv_len;
	uint  n_heads;
	uint  n_kv_heads;
	uint  head_dim;
	uint  sliding_window;
	float scale;
};

struct TtsLayerScaleParams {
	uint rows;
	uint dim;
	uint pad0;
	uint pad1;
};

struct TtsRvqLookupParams {
	uint n_frames;
	uint num_code_groups;
	uint codebook_size;
	uint vq_dim;
};

struct TtsTransposeParams {
	uint rows;
	uint cols;
	uint pad0;
	uint pad1;
};

struct TtsConv1dParams {
	uint in_len;
	uint out_len;
	uint out_channels;
	uint in_per_group;
	uint kernel_size;
	uint stride;
	uint dilation;
	uint groups;
	uint has_bias;
	uint replicate_pad; /* out-of-range taps read the nearest edge frame instead of zero */
	uint pad1;
	uint pad2;
};

struct TtsConvTranspose1dParams {
	uint in_len;
	uint out_len;
	uint in_channels;
	uint out_channels;
	uint kernel_size;
	uint stride;
	uint has_bias;
	uint pad0;
};

struct TtsSnakeParams {
	uint channels;
	uint len;
	uint pad0;
	uint pad1;
};

struct TtsLayerNormParams {
	uint  channels;
	uint  len;
	float eps;
	uint  in_is_tc; /* 0: [C, T] -> [T, C]; 1: [T, C] -> [T, C] */
};

struct TtsGammaResParams {
	uint channels;
	uint len;
	uint pad0;
	uint pad1;
};

struct TtsConv1dReflectParams {
	uint len;
	uint out_channels;
	uint in_channels;
	uint kernel_size;
	uint dilation;
	uint has_bias;
	uint act_mode; /* 0: none, 1: ReLU, 2: tanh */
	uint in_elem_offset;
	uint out_elem_offset;
	uint pad0;
	uint pad1;
	uint pad2;
};

struct TtsVecAddParams {
	uint count;
	uint a_elem_offset;
	uint b_elem_offset;
	uint dst_elem_offset;
	uint has_b;
	uint pad0;
	uint pad1;
	uint pad2;
};

struct TtsChannelLenParams {
	uint channels;
	uint len;
	uint has_res;
	uint pad0;
};

struct TtsRopeNeoxParams {
	uint n_tokens;
	uint n_heads;
	uint n_kv_heads;
	uint head_dim;
};

struct TtsRvqEncodeParams {
	uint n_frames;
	uint num_code_groups;
	uint codebook_size;
	uint cb_dim;
	uint group_idx;
	uint subtract_residual;
	uint pad0;
	uint pad1;
};

inline float tts_erf_f32(float x)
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

inline float tts_gelu_exact_core_f32(float x)
{
	return 0.5f * x * (1.0f + tts_erf_f32(x * 0.70710678118654752440f));
}

inline float tts_tg_sum(float v, threadgroup float *red, uint sg, uint lane, uint n_sg)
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

inline float tts_tg_max(float v, threadgroup float *red, uint sg, uint lane, uint n_sg)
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

inline float tts_tg_min_f32(float v, threadgroup float *red, uint sg, uint lane, uint n_sg)
{
	v = simd_min(v);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (lane == 0u)
		red[sg] = v;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float m = red[0];
	for (uint i = 1u; i < n_sg; i++)
		m = min(m, red[i]);
	return m;
}

inline uint tts_tg_min_u32(uint v, threadgroup uint *red, uint sg, uint lane, uint n_sg)
{
	v = simd_min(v);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (lane == 0u)
		red[sg] = v;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	uint m = red[0];
	for (uint i = 1u; i < n_sg; i++)
		m = min(m, red[i]);
	return m;
}

inline float tts_elu_core_f32(float x)
{
	if (x >= 0.0f)
		return x;
	if (x > -1.0e-4f)
		return x + 0.5f * x * x;
	return precise::exp(max(x, -40.0f)) - 1.0f;
}

inline uint tts_reflect_pos(int idx, uint T)
{
	if (T <= 1u)
		return 0u;
	const int period = 2 * int(T - 1u);
	int m = idx % period;
	if (m < 0)
		m += period;
	if (m >= int(T))
		m = period - m;
	return uint(m);
}

/* -------------------------------------------------------------------------- */
/* RMSNorm (in-place safe, optional x_elem_offset)                            */
/*   Grid: (rows, 1, 1) threadgroups of 256 threads                           */
/* -------------------------------------------------------------------------- */

kernel void tts_rmsnorm_f32(device const float       *x   [[buffer(0)]],
			    device const float       *w   [[buffer(1)]],
			    device float             *out [[buffer(2)]],
			    constant TtsRmsNormParams &p  [[buffer(3)]],
			    uint row                      [[threadgroup_position_in_grid]],
			    uint tid                      [[thread_index_in_threadgroup]],
			    uint sg                       [[simdgroup_index_in_threadgroup]],
			    uint lane                     [[thread_index_in_simdgroup]],
			    uint n_sg                     [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (row >= p.rows)
		return;

	device const float *xr = x + ulong(p.x_elem_offset) + ulong(row) * ulong(p.dim);
	device float       *yr = out + ulong(row) * ulong(p.dim);

	float ss = 0.0f;
	for (uint i = tid; i < p.dim; i += TTS_NORM_TG) {
		const float v = xr[i];
		ss = fma(v, v, ss);
	}
	const float mean_ss = tts_tg_sum(ss, red, sg, lane, n_sg) / float(p.dim);
	const float inv     = rsqrt(mean_ss + p.eps);

	for (uint i = tid; i < p.dim; i += TTS_NORM_TG)
		yr[i] = xr[i] * inv * w[i];
}

/* -------------------------------------------------------------------------- */
/* Per-head optional Q/K RMSNorm (before RoPE) + RoPE + KV cache write        */
/*   Grid: (n_heads + n_kv_heads, n_tokens, 1) threadgroups of 128 threads    */
/* -------------------------------------------------------------------------- */

kernel void tts_qk_norm_rope_f32(device float                *q        [[buffer(0)]],
				 device const float          *k        [[buffer(1)]],
				 device const float          *v        [[buffer(2)]],
				 device const float          *q_norm   [[buffer(3)]],
				 device const float          *k_norm   [[buffer(4)]],
				 device const float          *inv_freq [[buffer(5)]],
				 device float                *k_cache  [[buffer(6)]],
				 device float                *v_cache  [[buffer(7)]],
				 constant TtsQkNormRopeParams &p       [[buffer(8)]],
				 uint2 tgid                            [[threadgroup_position_in_grid]],
				 uint  tid                             [[thread_index_in_threadgroup]],
				 uint  sg                              [[simdgroup_index_in_threadgroup]],
				 uint  lane                            [[thread_index_in_simdgroup]],
				 uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint h_all = tgid.x;
	const uint t     = tgid.y;
	if (h_all >= p.n_heads + p.n_kv_heads || t >= p.n_tokens)
		return;

	const uint D       = p.head_dim;
	const uint half_d  = D >> 1;
	const bool is_q    = (h_all < p.n_heads);
	const uint h       = is_q ? h_all : (h_all - p.n_heads);
	const bool do_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
	device const float *norm_w = is_q ? q_norm : k_norm;

	threadgroup float sh[TTS_ROPE_MAX_HD];
	threadgroup float red[32];

	const ulong src_off = is_q
		? (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(D)
		: (ulong(t) * ulong(p.n_kv_heads) + ulong(h)) * ulong(D);
	device const float *src = is_q ? (q + src_off) : (k + src_off);

	for (uint i = tid; i < D; i += TTS_ROPE_TG)
		sh[i] = src[i];
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (do_norm) {
		float ss = 0.0f;
		for (uint i = tid; i < D; i += TTS_ROPE_TG) {
			const float val = sh[i];
			ss = fma(val, val, ss);
		}
		const float mean_ss = tts_tg_sum(ss, red, sg, lane, n_sg) / float(D);
		const float inv     = rsqrt(mean_ss + p.eps);
		for (uint i = tid; i < D; i += TTS_ROPE_TG)
			sh[i] = sh[i] * inv * norm_w[i];
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	const uint pos = p.start_pos + t;
	device float *dst = is_q
		? (q + src_off)
		: (k_cache + (ulong(pos) * ulong(p.n_kv_heads) + ulong(h)) * ulong(D));

	for (uint i = tid; i < half_d; i += TTS_ROPE_TG) {
		const float ang = float(pos) * inv_freq[i];
		const float c   = precise::cos(ang);
		const float s   = precise::sin(ang);
		const uint idx0 = (p.interleaved != 0u) ? (2u * i) : i;
		const uint idx1 = (p.interleaved != 0u) ? (2u * i + 1u) : (i + half_d);
		const float x0  = sh[idx0];
		const float x1  = sh[idx1];
		dst[idx0] = x0 * c - x1 * s;
		dst[idx1] = x0 * s + x1 * c;
	}

	if (!is_q) {
		device const float *v_src = v + src_off;
		device float       *v_dst = v_cache + (ulong(pos) * ulong(p.n_kv_heads) + ulong(h)) * ulong(D);
		for (uint i = tid; i < D; i += TTS_ROPE_TG)
			v_dst[i] = v_src[i];
	}
}

/* -------------------------------------------------------------------------- */
/* GEMM (32x32x32 simdgroup_float8x8) & small-M GEMV (FP16 & FP32 weights)    */
/* -------------------------------------------------------------------------- */

kernel void tts_gemm_f16(device const float     *A    [[buffer(0)]],
			 device const half      *B    [[buffer(1)]],
			 device const float     *bias [[buffer(2)]],
			 device float           *C    [[buffer(3)]],
			 constant TtsGemmParams &p    [[buffer(4)]],
			 uint2 tg                     [[threadgroup_position_in_grid]],
			 uint  tid                    [[thread_index_in_threadgroup]],
			 uint  sg                     [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_A[TTS_GEMM_TILE * TTS_GEMM_TILE];
	threadgroup float sh_B[TTS_GEMM_TILE * TTS_GEMM_TILE];
	threadgroup float sh_C[TTS_GEMM_TILE * TTS_GEMM_TILE];

	const uint m0   = tg.y * TTS_GEMM_TILE;
	const uint n0   = tg.x * TTS_GEMM_TILE;
	const uint sg_m = sg >> 1;
	const uint sg_n = sg & 1u;

	simdgroup_float8x8 acc[2][2];
	for (uint i = 0u; i < 2u; i++)
		for (uint j = 0u; j < 2u; j++)
			acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

	device const float *A_base = A + ulong(p.a_elem_offset);
	for (uint k0 = 0u; k0 < p.K; k0 += TTS_GEMM_TILE) {
		for (uint e = tid; e < TTS_GEMM_TILE * TTS_GEMM_TILE; e += 128u) {
			const uint rl = e >> 5;
			const uint kl = e & 31u;
			const uint gk = k0 + kl;
			const uint gm = m0 + rl;
			const uint gn = n0 + rl;
			sh_A[rl * TTS_GEMM_TILE + kl] =
				(gm < p.M && gk < p.K) ? A_base[ulong(gm) * ulong(p.K) + ulong(gk)] : 0.0f;
			sh_B[kl * TTS_GEMM_TILE + rl] =
				(gn < p.N && gk < p.K) ? float(B[ulong(gn) * ulong(p.K) + ulong(gk)]) : 0.0f;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		for (uint kk = 0u; kk < TTS_GEMM_TILE / 8u; kk++) {
			simdgroup_float8x8 a[2];
			simdgroup_float8x8 b[2];
			for (uint i = 0u; i < 2u; i++)
				simdgroup_load(a[i], sh_A + (sg_m * 16u + i * 8u) * TTS_GEMM_TILE + kk * 8u,
					       TTS_GEMM_TILE);
			for (uint j = 0u; j < 2u; j++)
				simdgroup_load(b[j], sh_B + (kk * 8u) * TTS_GEMM_TILE + sg_n * 16u + j * 8u,
					       TTS_GEMM_TILE);
			for (uint i = 0u; i < 2u; i++)
				for (uint j = 0u; j < 2u; j++)
					simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	for (uint i = 0u; i < 2u; i++)
		for (uint j = 0u; j < 2u; j++)
			simdgroup_store(acc[i][j],
					sh_C + (sg_m * 16u + i * 8u) * TTS_GEMM_TILE + sg_n * 16u + j * 8u,
					TTS_GEMM_TILE);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint e = tid; e < TTS_GEMM_TILE * TTS_GEMM_TILE; e += 128u) {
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

kernel void tts_gemv_f16(device const float     *A    [[buffer(0)]],
			 device const half      *B    [[buffer(1)]],
			 device const float     *bias [[buffer(2)]],
			 device float           *C    [[buffer(3)]],
			 constant TtsGemmParams &p    [[buffer(4)]],
			 uint2 tg                     [[threadgroup_position_in_grid]],
			 uint  sg                     [[simdgroup_index_in_threadgroup]],
			 uint  lane                   [[thread_index_in_simdgroup]])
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

kernel void tts_gemm_f32(device const float     *A    [[buffer(0)]],
			 device const float     *B    [[buffer(1)]],
			 device const float     *bias [[buffer(2)]],
			 device float           *C    [[buffer(3)]],
			 constant TtsGemmParams &p    [[buffer(4)]],
			 uint2 tg                     [[threadgroup_position_in_grid]],
			 uint  tid                    [[thread_index_in_threadgroup]],
			 uint  sg                     [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_A[TTS_GEMM_TILE * TTS_GEMM_TILE];
	threadgroup float sh_B[TTS_GEMM_TILE * TTS_GEMM_TILE];
	threadgroup float sh_C[TTS_GEMM_TILE * TTS_GEMM_TILE];

	const uint m0   = tg.y * TTS_GEMM_TILE;
	const uint n0   = tg.x * TTS_GEMM_TILE;
	const uint sg_m = sg >> 1;
	const uint sg_n = sg & 1u;

	simdgroup_float8x8 acc[2][2];
	for (uint i = 0u; i < 2u; i++)
		for (uint j = 0u; j < 2u; j++)
			acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

	device const float *A_base = A + ulong(p.a_elem_offset);
	for (uint k0 = 0u; k0 < p.K; k0 += TTS_GEMM_TILE) {
		for (uint e = tid; e < TTS_GEMM_TILE * TTS_GEMM_TILE; e += 128u) {
			const uint rl = e >> 5;
			const uint kl = e & 31u;
			const uint gk = k0 + kl;
			const uint gm = m0 + rl;
			const uint gn = n0 + rl;
			sh_A[rl * TTS_GEMM_TILE + kl] =
				(gm < p.M && gk < p.K) ? A_base[ulong(gm) * ulong(p.K) + ulong(gk)] : 0.0f;
			sh_B[kl * TTS_GEMM_TILE + rl] =
				(gn < p.N && gk < p.K) ? B[ulong(gn) * ulong(p.K) + ulong(gk)] : 0.0f;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		for (uint kk = 0u; kk < TTS_GEMM_TILE / 8u; kk++) {
			simdgroup_float8x8 a[2];
			simdgroup_float8x8 b[2];
			for (uint i = 0u; i < 2u; i++)
				simdgroup_load(a[i], sh_A + (sg_m * 16u + i * 8u) * TTS_GEMM_TILE + kk * 8u,
					       TTS_GEMM_TILE);
			for (uint j = 0u; j < 2u; j++)
				simdgroup_load(b[j], sh_B + (kk * 8u) * TTS_GEMM_TILE + sg_n * 16u + j * 8u,
					       TTS_GEMM_TILE);
			for (uint i = 0u; i < 2u; i++)
				for (uint j = 0u; j < 2u; j++)
					simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	for (uint i = 0u; i < 2u; i++)
		for (uint j = 0u; j < 2u; j++)
			simdgroup_store(acc[i][j],
					sh_C + (sg_m * 16u + i * 8u) * TTS_GEMM_TILE + sg_n * 16u + j * 8u,
					TTS_GEMM_TILE);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint e = tid; e < TTS_GEMM_TILE * TTS_GEMM_TILE; e += 128u) {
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

kernel void tts_gemv_f32(device const float     *A    [[buffer(0)]],
			 device const float     *B    [[buffer(1)]],
			 device const float     *bias [[buffer(2)]],
			 device float           *C    [[buffer(3)]],
			 constant TtsGemmParams &p    [[buffer(4)]],
			 uint2 tg                     [[threadgroup_position_in_grid]],
			 uint  sg                     [[simdgroup_index_in_threadgroup]],
			 uint  lane                   [[thread_index_in_simdgroup]])
{
	const uint n = tg.x * 4u + sg;
	const uint m = tg.y;
	if (n >= p.N || m >= p.M)
		return;

	device const float *A_row = A + ulong(p.a_elem_offset) + ulong(m) * ulong(p.K);
	device const float *B_row = B + ulong(n) * ulong(p.K);

	float acc = 0.0f;
	if ((p.K & 3u) == 0u && (p.a_elem_offset & 3u) == 0u) {
		const uint k4 = p.K >> 2;
		device const float4 *A4 = (device const float4 *)A_row;
		device const float4 *B4 = (device const float4 *)B_row;
		for (uint k = lane; k < k4; k += 32u) {
			const float4 a = A4[k];
			const float4 b = B4[k];
			acc = fma(a.x, b.x, acc);
			acc = fma(a.y, b.y, acc);
			acc = fma(a.z, b.z, acc);
			acc = fma(a.w, b.w, acc);
		}
	} else {
		for (uint k = lane; k < p.K; k += 32u)
			acc = fma(A_row[k], B_row[k], acc);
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
/* SwiGLU: gate[i] = silu(gate[i]) * up[i]                                    */
/* -------------------------------------------------------------------------- */

kernel void tts_swiglu_f32(device float          *gate [[buffer(0)]],
			   device const float    *up   [[buffer(1)]],
			   constant TtsElemParams &p   [[buffer(2)]],
			   uint gid                    [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	gate[gid] = silu_f32(gate[gid]) * up[gid];
}

/* -------------------------------------------------------------------------- */
/* Causal GQA with optional sliding_window and multi-tile online softmax      */
/*   Grid: (n_heads, n_tokens, 1) threadgroups of 128 threads                 */
/* -------------------------------------------------------------------------- */

kernel void tts_gqa_attn_f32(device const float       *q   [[buffer(0)]],
			     device const float       *k   [[buffer(1)]],
			     device const float       *v   [[buffer(2)]],
			     device float             *out [[buffer(3)]],
			     constant TtsGqaAttnParams &p  [[buffer(4)]],
			     uint2 tgid                    [[threadgroup_position_in_grid]],
			     uint  tid                     [[thread_index_in_threadgroup]],
			     uint  sg                      [[simdgroup_index_in_threadgroup]],
			     uint  lane                    [[thread_index_in_simdgroup]],
			     uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint head = tgid.x;
	const uint qrow = tgid.y;
	if (head >= p.n_heads || qrow >= p.n_tokens)
		return;

	const uint  D         = p.head_dim;
	const uint  group_sz  = p.n_heads / p.n_kv_heads;
	const uint  kh        = head / group_sz;
	const ulong q_stride  = ulong(p.n_heads) * ulong(D);
	const ulong kv_stride = ulong(p.n_kv_heads) * ulong(D);

	const uint q_pos  = p.start_pos + qrow;
	const uint min_ki = (p.sliding_window > 0u && q_pos >= p.sliding_window)
		? (q_pos + 1u - p.sliding_window)
		: 0u;
	const uint max_ki = min(p.kv_len, q_pos + 1u);

	device float *oh = out + ulong(qrow) * q_stride + ulong(head) * ulong(D);
	if (min_ki >= max_ki) {
		for (uint i = tid; i < D; i += TTS_ATTN_TG)
			oh[i] = 0.0f;
		return;
	}

	threadgroup float q_sh[TTS_ATTN_MAX_HD];
	threadgroup float p_sh[TTS_ATTN_TG];
	threadgroup float red[32];

	device const float *qh = q + ulong(qrow) * q_stride + ulong(head) * ulong(D);
	for (uint i = tid; i < D; i += TTS_ATTN_TG)
		q_sh[i] = qh[i];

	float acc[TTS_ATTN_ACC];
	for (uint a = 0u; a < TTS_ATTN_ACC; a++)
		acc[a] = 0.0f;
	float run_max = -1.0e30f;
	float run_sum = 0.0f;

	for (uint t0 = min_ki; t0 < max_ki; t0 += TTS_ATTN_TG) {
		threadgroup_barrier(mem_flags::mem_threadgroup);

		float s = -1.0e30f;
		const uint kt = t0 + tid;
		if (kt < max_ki) {
			device const float *kr = k + ulong(kt) * kv_stride + ulong(kh) * ulong(D);
			float dot = 0.0f;
			for (uint i = 0u; i < D; i++)
				dot = fma(q_sh[i], kr[i], dot);
			s = dot * p.scale;
		}

		const float tile_max = tts_tg_max(s, red, sg, lane, n_sg);
		const float new_max  = (t0 == min_ki) ? tile_max : max(run_max, tile_max);
		const float corr     = (t0 == min_ki) ? 0.0f : precise::exp(run_max - new_max);
		const float pj       = (kt < max_ki) ? precise::exp(s - new_max) : 0.0f;
		p_sh[tid] = pj;
		const float tile_sum = tts_tg_sum(pj, red, sg, lane, n_sg);
		run_sum = run_sum * corr + tile_sum;
		run_max = new_max;

		const uint n_valid = min(TTS_ATTN_TG, max_ki - t0);
		for (uint a = 0u; a < TTS_ATTN_ACC; a++) {
			const uint d = tid + a * TTS_ATTN_TG;
			if (d >= D)
				continue;
			float o = acc[a] * corr;
			for (uint j = 0u; j < n_valid; j++)
				o = fma(p_sh[j], v[ulong(t0 + j) * kv_stride + ulong(kh) * ulong(D) + d], o);
			acc[a] = o;
		}
	}

	const float inv = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
	for (uint a = 0u; a < TTS_ATTN_ACC; a++) {
		const uint d = tid + a * TTS_ATTN_TG;
		if (d < D)
			oh[d] = acc[a] * inv;
	}
}

/* -------------------------------------------------------------------------- */
/* LayerScale residual add: dst[r, c] += scale[c] * src[r, c]                 */
/* -------------------------------------------------------------------------- */

kernel void tts_layer_scale_add_f32(device const float          *src   [[buffer(0)]],
				    device const float          *scale [[buffer(1)]],
				    device float                *dst   [[buffer(2)]],
				    constant TtsLayerScaleParams &p    [[buffer(3)]],
				    uint gid                           [[thread_position_in_grid]])
{
	const ulong total = ulong(p.rows) * ulong(p.dim);
	if (ulong(gid) >= total)
		return;
	const uint c = gid % p.dim;
	dst[gid] = fma(scale[c], src[gid], dst[gid]);
}

/* -------------------------------------------------------------------------- */
/* 12 Hz Speech Tokenizer Decoder kernels                                     */
/* -------------------------------------------------------------------------- */

kernel void tts_rvq_lookup_f32(device const int           *codes     [[buffer(0)]],
			       device const float         *first_cb  [[buffer(1)]],
			       device const float         *rest_cb   [[buffer(2)]],
			       device float               *first_out [[buffer(3)]],
			       device float               *rest_out  [[buffer(4)]],
			       constant TtsRvqLookupParams &p        [[buffer(5)]],
			       uint gid                              [[thread_position_in_grid]])
{
	const ulong total = ulong(p.n_frames) * ulong(p.vq_dim);
	if (ulong(gid) >= total)
		return;

	const uint t  = gid / p.vq_dim;
	const uint d  = gid % p.vq_dim;
	const uint c0 = uint(codes[ulong(t) * ulong(p.num_code_groups)]);
	first_out[gid] = first_cb[ulong(c0) * ulong(p.vq_dim) + ulong(d)];

	float r_acc = 0.0f;
	for (uint g = 1u; g < p.num_code_groups; g++) {
		const uint cg = uint(codes[ulong(t) * ulong(p.num_code_groups) + ulong(g)]);
		const ulong idx =
			(ulong(g - 1u) * ulong(p.codebook_size) + ulong(cg)) * ulong(p.vq_dim) + ulong(d);
		r_acc += rest_cb[idx];
	}
	rest_out[gid] = r_acc;
}

kernel void tts_transpose_f32(device const float          *in  [[buffer(0)]],
			      device float                *out [[buffer(1)]],
			      constant TtsTransposeParams &p   [[buffer(2)]],
			      uint2 gid                        [[thread_position_in_grid]],
			      uint2 lid                        [[thread_position_in_threadgroup]],
			      uint2 tg                         [[threadgroup_position_in_grid]])
{
	threadgroup float tile[16][17];
	const uint r = gid.y;
	const uint c = gid.x;
	if (r < p.rows && c < p.cols)
		tile[lid.y][lid.x] = in[ulong(r) * ulong(p.cols) + ulong(c)];
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint out_r = tg.x * 16u + lid.y;
	const uint out_c = tg.y * 16u + lid.x;
	if (out_r < p.cols && out_c < p.rows)
		out[ulong(out_r) * ulong(p.rows) + ulong(out_c)] = tile[lid.x][lid.y];
}

kernel void tts_causal_conv1d_f32(device const float       *in  [[buffer(0)]],
				  device const float       *w   [[buffer(1)]],
				  device const float       *b   [[buffer(2)]],
				  device float             *out [[buffer(3)]],
				  constant TtsConv1dParams &p   [[buffer(4)]],
				  uint2 gid                     [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint o = gid.y;
	if (t >= p.out_len || o >= p.out_channels)
		return;

	const uint out_per_grp = p.out_channels / p.groups;
	const uint g           = o / out_per_grp;
	const uint ic_base     = g * p.in_per_group;

	float acc = (p.has_bias != 0u) ? b[o] : 0.0f;
	device const float *wo = w + ulong(o) * ulong(p.in_per_group) * ulong(p.kernel_size);
	for (uint ic = 0u; ic < p.in_per_group; ic++) {
		device const float *xin = in + ulong(ic_base + ic) * ulong(p.in_len);
		device const float *wic = wo + ulong(ic) * ulong(p.kernel_size);
		for (uint k = 0u; k < p.kernel_size; k++) {
			const int in_t = int(t + 1u) * int(p.stride) - 1 -
					 int(p.kernel_size - 1u - k) * int(p.dilation);
			if (in_t >= 0 && in_t < int(p.in_len))
				acc = fma(xin[in_t], wic[k], acc);
		}
	}
	out[ulong(o) * ulong(p.out_len) + ulong(t)] = acc;
}

kernel void tts_causal_conv_transpose1d_f32(device const float                *in  [[buffer(0)]],
					    device const float                *w   [[buffer(1)]],
					    device const float                *b   [[buffer(2)]],
					    device float                      *out [[buffer(3)]],
					    constant TtsConvTranspose1dParams &p   [[buffer(4)]],
					    uint2 gid                              [[thread_position_in_grid]])
{
	const uint t_out = gid.x;
	const uint o     = gid.y;
	if (t_out >= p.out_len || o >= p.out_channels)
		return;

	float acc = (p.has_bias != 0u) ? b[o] : 0.0f;
	const uint k0 = t_out % p.stride;
	for (uint k = k0; k < p.kernel_size; k += p.stride) {
		if (k > t_out)
			break;
		const uint t_in = (t_out - k) / p.stride;
		if (t_in >= p.in_len)
			continue;
		for (uint ic = 0u; ic < p.in_channels; ic++) {
			const float xv = in[ulong(ic) * ulong(p.in_len) + ulong(t_in)];
			const float wv = w[(ulong(ic) * ulong(p.out_channels) + ulong(o)) *
					   ulong(p.kernel_size) + ulong(k)];
			acc = fma(xv, wv, acc);
		}
	}
	out[ulong(o) * ulong(p.out_len) + ulong(t_out)] = acc;
}

kernel void tts_snake_beta_f32(device const float      *in    [[buffer(0)]],
			       device const float      *alpha [[buffer(1)]],
			       device const float      *beta  [[buffer(2)]],
			       device float            *out   [[buffer(3)]],
			       constant TtsSnakeParams &p     [[buffer(4)]],
			       uint2 gid                      [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.len || c >= p.channels)
		return;

	const float a     = precise::exp(alpha[c]);
	const float inv_b = 1.0f / (precise::exp(beta[c]) + 1.0e-9f);
	const ulong idx   = ulong(c) * ulong(p.len) + ulong(t);
	const float x     = in[idx];
	const float s     = precise::sin(a * x);
	out[idx]          = fma(s * s, inv_b, x);
}

/* Channel-wise LayerNorm reading [C, T] (in_is_tc==0) or [T, C] (in_is_tc==1) and writing [T, C]. */
kernel void tts_layernorm_f32(device const float          *in     [[buffer(0)]],
			      device const float          *w      [[buffer(1)]],
			      device const float          *b      [[buffer(2)]],
			      device float                *out_tc [[buffer(3)]],
			      constant TtsLayerNormParams &p      [[buffer(4)]],
			      uint t                              [[threadgroup_position_in_grid]],
			      uint tid                            [[thread_index_in_threadgroup]],
			      uint sg                             [[simdgroup_index_in_threadgroup]],
			      uint lane                           [[thread_index_in_simdgroup]],
			      uint n_sg                           [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (t >= p.len)
		return;

	const uint  C         = p.channels;
	const uint  T         = p.len;
	const ulong in_base   = (p.in_is_tc != 0u) ? (ulong(t) * ulong(C)) : ulong(t);
	const ulong in_stride = (p.in_is_tc != 0u) ? 1ul : ulong(T);

	float sum = 0.0f;
	for (uint c = tid; c < C; c += TTS_NORM_TG)
		sum += in[in_base + ulong(c) * in_stride];
	const float mean = tts_tg_sum(sum, red, sg, lane, n_sg) / float(C);

	float var_acc = 0.0f;
	for (uint c = tid; c < C; c += TTS_NORM_TG) {
		const float d = in[in_base + ulong(c) * in_stride] - mean;
		var_acc = fma(d, d, var_acc);
	}
	const float var = tts_tg_sum(var_acc, red, sg, lane, n_sg) / float(C);
	const float inv = rsqrt(var + p.eps);

	device float *yt = out_tc + ulong(t) * ulong(C);
	for (uint c = tid; c < C; c += TTS_NORM_TG) {
		const float norm = (in[in_base + ulong(c) * in_stride] - mean) * inv;
		yt[c] = fma(norm, w[c], b[c]);
	}
}

kernel void tts_gelu_exact_f32(device float          *data [[buffer(0)]],
			       constant TtsElemParams &p   [[buffer(1)]],
			       uint gid                    [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	data[gid] = tts_gelu_exact_core_f32(data[gid]);
}

/* res[c, t] += gamma[c] * x[t, c] */
kernel void tts_gamma_res_add_f32(device const float         *x     [[buffer(0)]],
				  device const float         *gamma [[buffer(1)]],
				  device float               *res   [[buffer(2)]],
				  constant TtsGammaResParams &p     [[buffer(3)]],
				  uint2 gid                         [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.len || c >= p.channels)
		return;

	const ulong res_idx = ulong(c) * ulong(p.len) + ulong(t);
	const ulong x_idx   = ulong(t) * ulong(p.channels) + ulong(c);
	res[res_idx] = fma(gamma[c], x[x_idx], res[res_idx]);
}

kernel void tts_res_add_f32(device const float    *src [[buffer(0)]],
			    device float          *dst [[buffer(1)]],
			    constant TtsElemParams &p  [[buffer(2)]],
			    uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] += src[gid];
}

kernel void tts_clamp_f32(device float          *data [[buffer(0)]],
			  constant TtsElemParams &p   [[buffer(1)]],
			  uint gid                    [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	data[gid] = clamp(data[gid], -1.0f, 1.0f);
}

/* -------------------------------------------------------------------------- */
/* Base Voice Cloning Encoders: ECAPA-TDNN + Mimi 12 Hz Encoder               */
/* -------------------------------------------------------------------------- */

/* Reflect-padded 1D convolution with optional dilation & activation (0: none, 1: ReLU, 2: tanh). */
kernel void tts_conv1d_reflect_f32(device const float              *in  [[buffer(0)]],
				   device const float              *w   [[buffer(1)]],
				   device const float              *b   [[buffer(2)]],
				   device float                    *out [[buffer(3)]],
				   constant TtsConv1dReflectParams &p   [[buffer(4)]],
				   uint2 gid                            [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint o = gid.y;
	if (t >= p.len || o >= p.out_channels)
		return;

	const int pad = int((p.kernel_size - 1u) * p.dilation) / 2;
	float acc = (p.has_bias != 0u) ? b[o] : 0.0f;
	device const float *in_base = in + ulong(p.in_elem_offset);
	device const float *wo      = w + ulong(o) * ulong(p.in_channels) * ulong(p.kernel_size);

	for (uint ic = 0u; ic < p.in_channels; ic++) {
		device const float *xin = in_base + ulong(ic) * ulong(p.len);
		device const float *wic = wo + ulong(ic) * ulong(p.kernel_size);
		for (uint k = 0u; k < p.kernel_size; k++) {
			const int  pos = int(t) - pad + int(k * p.dilation);
			const uint rp  = tts_reflect_pos(pos, p.len);
			acc = fma(xin[rp], wic[k], acc);
		}
	}

	if (p.act_mode == 1u)
		acc = max(acc, 0.0f);
	else if (p.act_mode == 2u)
		acc = precise::tanh(clamp(max(acc, 0.0f), -15.0f, 15.0f));

	out[ulong(p.out_elem_offset) + ulong(o) * ulong(p.len) + ulong(t)] = acc;
}

/* Offset vector copy / add: dst[dst_off + i] = a[a_off + i] + (has_b ? b[b_off + i] : 0). */
kernel void tts_vec_add_f32(device const float       *a   [[buffer(0)]],
			    device const float       *b   [[buffer(1)]],
			    device float             *dst [[buffer(2)]],
			    constant TtsVecAddParams &p   [[buffer(3)]],
			    uint gid                      [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	float v = a[ulong(p.a_elem_offset) + ulong(gid)];
	if (p.has_b != 0u)
		v += b[ulong(p.b_elem_offset) + ulong(gid)];
	dst[ulong(p.dst_elem_offset) + ulong(gid)] = v;
}

/* Global temporal mean per channel: out_mean[c] = mean_t(in[c, t]). */
kernel void tts_channel_mean_f32(device const float           *in       [[buffer(0)]],
				 device float                 *out_mean [[buffer(1)]],
				 constant TtsChannelLenParams &p        [[buffer(2)]],
				 uint c                                 [[threadgroup_position_in_grid]],
				 uint tid                               [[thread_index_in_threadgroup]],
				 uint sg                                [[simdgroup_index_in_threadgroup]],
				 uint lane                              [[thread_index_in_simdgroup]],
				 uint n_sg                              [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (c >= p.channels)
		return;

	device const float *xc = in + ulong(c) * ulong(p.len);
	float sum = 0.0f;
	for (uint t = tid; t < p.len; t += TTS_NORM_TG)
		sum += xc[t];
	const float mean = tts_tg_sum(sum, red, sg, lane, n_sg) / float(p.len);
	if (tid == 0u)
		out_mean[c] = mean;
}

/* Squeeze-and-Excitation sigmoid gate + optional residual: y[c,t] = y[c,t]*sig(gate[c]) + res. */
kernel void tts_se_gate_res_f32(device float                 *y     [[buffer(0)]],
				device const float           *gate  [[buffer(1)]],
				device const float           *x_res [[buffer(2)]],
				constant TtsChannelLenParams &p     [[buffer(3)]],
				uint2 gid                           [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint c = gid.y;
	if (t >= p.len || c >= p.channels)
		return;

	const float g   = 1.0f / (1.0f + precise::exp(-clamp(gate[c], -40.0f, 40.0f)));
	const ulong idx = ulong(c) * ulong(p.len) + ulong(t);
	float v = y[idx] * g;
	if (p.has_res != 0u)
		v += x_res[idx];
	y[idx] = v;
}

/* ASP statistics concatenation: [m, broadcast(mean(m)), broadcast(std(m))] -> [3*C, T]. */
kernel void tts_asp_stats_cat_f32(device const float           *m       [[buffer(0)]],
				  device float                 *asp_cat [[buffer(1)]],
				  constant TtsChannelLenParams &p       [[buffer(2)]],
				  uint c                                [[threadgroup_position_in_grid]],
				  uint tid                              [[thread_index_in_threadgroup]],
				  uint sg                               [[simdgroup_index_in_threadgroup]],
				  uint lane                             [[thread_index_in_simdgroup]],
				  uint n_sg                             [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (c >= p.channels)
		return;

	const uint C = p.channels;
	const uint T = p.len;
	device const float *mc = m + ulong(c) * ulong(T);

	float sum = 0.0f;
	for (uint t = tid; t < T; t += TTS_NORM_TG)
		sum += mc[t];
	const float mean = tts_tg_sum(sum, red, sg, lane, n_sg) / float(T);

	float var_acc = 0.0f;
	for (uint t = tid; t < T; t += TTS_NORM_TG) {
		const float d = mc[t] - mean;
		var_acc = fma(d, d, var_acc);
	}
	const float var     = tts_tg_sum(var_acc, red, sg, lane, n_sg) / float(T);
	const float std_val = sqrt(max(var, 1.0e-12f));

	device float *dst_x = asp_cat + ulong(c) * ulong(T);
	device float *dst_m = asp_cat + ulong(C + c) * ulong(T);
	device float *dst_s = asp_cat + ulong(2u * C + c) * ulong(T);
	for (uint t = tid; t < T; t += TTS_NORM_TG) {
		dst_x[t] = mc[t];
		dst_m[t] = mean;
		dst_s[t] = std_val;
	}
}

/* ASP channel-wise softmax over asp_logits[c, t] and weighted mean/std pooling into [2*C]. */
kernel void tts_asp_pool_f32(device const float           *m          [[buffer(0)]],
			     device const float           *asp_logits [[buffer(1)]],
			     device float                 *pooled     [[buffer(2)]],
			     constant TtsChannelLenParams &p          [[buffer(3)]],
			     uint c                                   [[threadgroup_position_in_grid]],
			     uint tid                                 [[thread_index_in_threadgroup]],
			     uint sg                                  [[simdgroup_index_in_threadgroup]],
			     uint lane                                [[thread_index_in_simdgroup]],
			     uint n_sg                                [[simdgroups_per_threadgroup]])
{
	threadgroup float red[32];
	if (c >= p.channels)
		return;

	const uint C = p.channels;
	const uint T = p.len;
	device const float *mc = m + ulong(c) * ulong(T);
	device const float *lc = asp_logits + ulong(c) * ulong(T);

	float local_max = -FLT_MAX;
	for (uint t = tid; t < T; t += TTS_NORM_TG)
		local_max = max(local_max, lc[t]);
	const float max_l = tts_tg_max(local_max, red, sg, lane, n_sg);

	float local_sum = 0.0f;
	for (uint t = tid; t < T; t += TTS_NORM_TG)
		local_sum += precise::exp(lc[t] - max_l);
	const float sum_e = tts_tg_sum(local_sum, red, sg, lane, n_sg);
	const float inv   = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

	float local_wm = 0.0f;
	for (uint t = tid; t < T; t += TTS_NORM_TG) {
		const float w = precise::exp(lc[t] - max_l) * inv;
		local_wm = fma(w, mc[t], local_wm);
	}
	const float wmean = tts_tg_sum(local_wm, red, sg, lane, n_sg);

	float local_wv = 0.0f;
	for (uint t = tid; t < T; t += TTS_NORM_TG) {
		const float w = precise::exp(lc[t] - max_l) * inv;
		const float d = mc[t] - wmean;
		local_wv = fma(w, d * d, local_wv);
	}
	const float wvar = tts_tg_sum(local_wv, red, sg, lane, n_sg);

	if (tid == 0u) {
		pooled[c]     = wmean;
		pooled[C + c] = sqrt(max(wvar, 1.0e-12f));
	}
}

/* Elementwise ELU (in-place or out-of-place safe). */
kernel void tts_elu_f32(device const float    *in  [[buffer(0)]],
			device float          *out [[buffer(1)]],
			constant TtsElemParams &p  [[buffer(2)]],
			uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	out[gid] = tts_elu_core_f32(in[gid]);
}

/* Mimi causal strided 1D convolution (dilation 1 only): left_pad = K - S, out_T = (T + S - 1) / S.
 * Out-of-range taps read zero, or the clamped edge frame when replicate_pad is set. */
kernel void tts_mimi_causal_conv1d_f32(device const float       *in  [[buffer(0)]],
				       device const float       *w   [[buffer(1)]],
				       device const float       *b   [[buffer(2)]],
				       device float             *out [[buffer(3)]],
				       constant TtsConv1dParams &p   [[buffer(4)]],
				       uint2 gid                     [[thread_position_in_grid]])
{
	const uint t = gid.x;
	const uint o = gid.y;
	if (t >= p.out_len || o >= p.out_channels)
		return;

	const uint out_per_grp = p.out_channels / p.groups;
	const uint g           = o / out_per_grp;
	const uint ic_base     = g * p.in_per_group;
	const int  left_pad    = int(p.kernel_size) - int(p.stride);
	const int  base        = int(t) * int(p.stride) - left_pad;
	const bool replicate   = (p.replicate_pad != 0u);

	float acc = (p.has_bias != 0u) ? b[o] : 0.0f;
	device const float *wo = w + ulong(o) * ulong(p.in_per_group) * ulong(p.kernel_size);
	for (uint ic = 0u; ic < p.in_per_group; ic++) {
		device const float *xin = in + ulong(ic_base + ic) * ulong(p.in_len);
		device const float *wic = wo + ulong(ic) * ulong(p.kernel_size);
		for (uint k = 0u; k < p.kernel_size; k++) {
			const int in_t = base + int(k);
			if (replicate) {
				acc = fma(xin[clamp(in_t, 0, int(p.in_len) - 1)], wic[k], acc);
			} else if (in_t >= 0 && in_t < int(p.in_len)) {
				acc = fma(xin[in_t], wic[k], acc);
			}
		}
	}
	out[ulong(o) * ulong(p.out_len) + ulong(t)] = acc;
}

/* In-place NeoX RoPE on Q and K (no Q/K norm, no KV cache copy). Grid: (n_heads + n_kv_heads, n_tokens, 1). */
kernel void tts_rope_neox_f32(device float              *q        [[buffer(0)]],
			      device float              *k        [[buffer(1)]],
			      device const float        *inv_freq [[buffer(2)]],
			      constant TtsRopeNeoxParams &p       [[buffer(3)]],
			      uint2 tgid                          [[threadgroup_position_in_grid]],
			      uint  tid                           [[thread_index_in_threadgroup]])
{
	const uint h_all = tgid.x;
	const uint t     = tgid.y;
	if (h_all >= p.n_heads + p.n_kv_heads || t >= p.n_tokens)
		return;

	const uint D      = p.head_dim;
	const uint half_d = D >> 1;
	const bool is_q   = (h_all < p.n_heads);
	const uint h      = is_q ? h_all : (h_all - p.n_heads);
	const ulong off   = is_q
		? (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(D)
		: (ulong(t) * ulong(p.n_kv_heads) + ulong(h)) * ulong(D);
	device float *vec = (is_q ? q : k) + off;

	for (uint i = tid; i < half_d; i += TTS_ROPE_TG) {
		const float ang = float(t) * inv_freq[i];
		const float c   = precise::cos(ang);
		const float s   = precise::sin(ang);
		const float x0  = vec[i];
		const float x1  = vec[i + half_d];
		vec[i]          = x0 * c - x1 * s;
		vec[i + half_d] = x1 * c + x0 * s;
	}
}

/* Nearest-L2 codebook search per frame with optional in-place residual subtraction. Grid: (n_frames, 1, 1). */
kernel void tts_rvq_nearest_l2_f32(device float                *vecs      [[buffer(0)]],
				   device const float          *codebook  [[buffer(1)]],
				   device int                  *out_codes [[buffer(2)]],
				   constant TtsRvqEncodeParams &p         [[buffer(3)]],
				   uint t                                 [[threadgroup_position_in_grid]],
				   uint tid                               [[thread_index_in_threadgroup]],
				   uint sg                                [[simdgroup_index_in_threadgroup]],
				   uint lane                              [[thread_index_in_simdgroup]],
				   uint n_sg                              [[simdgroups_per_threadgroup]])
{
	threadgroup float q_sh[512];
	threadgroup float red_f[32];
	threadgroup uint  red_u[32];
	if (t >= p.n_frames)
		return;

	device float *vec = vecs + ulong(t) * ulong(p.cb_dim);
	if (p.cb_dim <= 512u) {
		for (uint d = tid; d < p.cb_dim; d += TTS_NORM_TG)
			q_sh[d] = vec[d];
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	float best_dist = INFINITY;
	uint  best_idx  = 0xFFFFFFFFu;
	for (uint c = tid; c < p.codebook_size; c += TTS_NORM_TG) {
		device const float *row = codebook + ulong(c) * ulong(p.cb_dim);
		float dist = 0.0f;
		if (p.cb_dim <= 512u) {
			for (uint d = 0u; d < p.cb_dim; d++) {
				const float diff = q_sh[d] - row[d];
				dist = fma(diff, diff, dist);
			}
		} else {
			for (uint d = 0u; d < p.cb_dim; d++) {
				const float diff = vec[d] - row[d];
				dist = fma(diff, diff, dist);
			}
		}
		if (dist < best_dist) {
			best_dist = dist;
			best_idx  = c;
		}
	}

	const float min_dist = tts_tg_min_f32(best_dist, red_f, sg, lane, n_sg);
	const uint  cand_idx = (best_dist == min_dist) ? best_idx : 0xFFFFFFFFu;
	uint        best     = tts_tg_min_u32(cand_idx, red_u, sg, lane, n_sg);
	/* NaN/Inf distances never win a comparison: fall back to code 0 instead of indexing OOB. */
	if (best >= p.codebook_size)
		best = 0u;

	if (tid == 0u)
		out_codes[ulong(t) * ulong(p.num_code_groups) + ulong(p.group_idx)] = int(best);

	if (p.subtract_residual != 0u) {
		device const float *row = codebook + ulong(best) * ulong(p.cb_dim);
		for (uint d = tid; d < p.cb_dim; d += TTS_NORM_TG)
			vec[d] -= row[d];
	}
}

#endif /* CINDER_METAL_TTS_OPS_METAL */
