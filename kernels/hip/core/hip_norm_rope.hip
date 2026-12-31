/*
 * Cinder: kernels/hip/core/hip_norm_rope.hip
 *
 * RMSNorm, Q/K/V split, RoPE / MRoPE, attn temp scale, hidden inject, and contiguous KV write.
 */
#ifndef CINDER_HIP_NORM_ROPE_HIP
#define CINDER_HIP_NORM_ROPE_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 2. rmsnorm: per-row RMSNorm (supports in-place and x_elem_offset)          */
/*    Grid: (n_rows, 1, 1), Block: (128 or 256, 1, 1) (4 or 8 wave32 warps)   */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void rmsnorm_scaled_impl(const float *x,
						    const float *w,
						    float       *out,
						    uint32_t     n_rows,
						    uint32_t     dim,
						    float        eps,
						    uint32_t     x_elem_offset,
						    float        scale)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_rows)
		return;

	const float *xr = x + static_cast<uint64_t>(x_elem_offset) +
			  static_cast<uint64_t>(tgid) * static_cast<uint64_t>(dim);
	float *yr = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(dim);

	float ss = 0.0f;
	for (uint32_t i = tid; i < dim; i += tg_size) {
		const float v = xr[i];
		ss = fmaf(v, v, ss);
	}

	ss = wave32_sum(ss);
	__shared__ float sh_sum[32];
	if (lane == 0u)
		sh_sum[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_sum[lane] : 0.0f;
		val = wave32_sum(val);
		if (lane == 0u)
			sh_sum[0] = rsqrtf(val / static_cast<float>(dim) + eps);
	}
	__syncthreads();

	const float inv = sh_sum[0] * scale;
	if (w != nullptr) {
		for (uint32_t i = tid; i < dim; i += tg_size)
			yr[i] = xr[i] * inv * w[i];
	} else {
		for (uint32_t i = tid; i < dim; i += tg_size)
			yr[i] = xr[i] * inv;
	}
}

extern "C" __global__ __launch_bounds__(256) void rmsnorm(const float *x,
				   const float *w,
				   float       *out,
				   uint32_t     n_rows,
				   uint32_t     dim,
				   float        eps,
				   uint32_t     x_elem_offset)
{
	rmsnorm_scaled_impl(x, w, out, n_rows, dim, eps, x_elem_offset, 1.0f);
}

/* Unit RMSNorm * scalar scale * optional vector weight w (Gemma4TextRouter: scale = 1 / sqrt(d_model)). */
extern "C" __global__ __launch_bounds__(256) void rmsnorm_unit_scale(const float *x,
					      const float *w,
					      float       *out,
					      uint32_t     n_rows,
					      uint32_t     dim,
					      float        eps,
					      float        scale)
{
	rmsnorm_scaled_impl(x, w, out, n_rows, dim, eps, 0u, scale);
}

extern "C" __global__ __launch_bounds__(256) void add_residual_rmsnorm(float       *h,
								       const float *delta,
								       const float *w,
								       float       *out,
								       uint32_t     n_rows,
								       uint32_t     dim,
								       float        eps)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_rows)
		return;

	const uint64_t row_off = static_cast<uint64_t>(tgid) * static_cast<uint64_t>(dim);
	float         *hr      = h + row_off;
	const float   *dr      = delta + row_off;
	float         *yr      = out + row_off;

	float ss = 0.0f;
	for (uint32_t i = tid; i < dim; i += tg_size) {
		const float v = hr[i] + dr[i];
		hr[i] = v;
		ss = fmaf(v, v, ss);
	}

	ss = wave32_sum(ss);
	__shared__ float sh_sum[32];
	if (lane == 0u)
		sh_sum[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_sum[lane] : 0.0f;
		val = wave32_sum(val);
		if (lane == 0u)
			sh_sum[0] = rsqrtf(val / static_cast<float>(dim) + eps);
	}
	__syncthreads();

	const float inv = sh_sum[0];
	for (uint32_t i = tid; i < dim; i += tg_size)
		yr[i] = hr[i] * inv * w[i];
}

/* -------------------------------------------------------------------------- */
/* 4. Full-attention prep: split_q_gate, rope_apply, kv_cache_write           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void split_q_gate(const float *q_raw,
					float       *q_out,
					float       *gate_out,
					uint32_t     n_tokens,
					uint32_t     n_heads,
					uint32_t     head_dim)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * n_heads * head_dim;
	if (gid >= total)
		return;

	const uint32_t head_idx = gid / head_dim;
	const uint32_t d        = gid % head_dim;
	const uint64_t src_base = static_cast<uint64_t>(head_idx) * static_cast<uint64_t>(2u * head_dim);
	q_out[gid]    = q_raw[src_base + d];
	gate_out[gid] = q_raw[src_base + head_dim + d];
}

/* split_qkv_rows: split fused [n_tokens, q_dim + 2 * kv_dim] rows into separate q, k, v buffers. */
extern "C" __global__ __launch_bounds__(256) void split_qkv_rows(const float *qkv,
								  float       *q,
								  float       *k,
								  float       *v,
								  uint32_t     n_tokens,
								  uint32_t     q_dim,
								  uint32_t     kv_dim)
{
	const uint64_t gid     = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t qkv_dim = static_cast<uint64_t>(q_dim) + 2ull * static_cast<uint64_t>(kv_dim);
	const uint64_t total   = static_cast<uint64_t>(n_tokens) * qkv_dim;
	if (gid >= total)
		return;
	const uint64_t t   = gid / qkv_dim;
	const uint64_t col = gid - t * qkv_dim;
	const float    val = qkv[gid];
	if (col < q_dim) {
		q[t * static_cast<uint64_t>(q_dim) + col] = val;
	} else if (col < static_cast<uint64_t>(q_dim) + static_cast<uint64_t>(kv_dim)) {
		k[t * static_cast<uint64_t>(kv_dim) + (col - q_dim)] = val;
	} else {
		v[t * static_cast<uint64_t>(kv_dim) + (col - q_dim - kv_dim)] = val;
	}
}

/* split_pair_rows: split fused [n_tokens, a_dim + b_dim] rows into separate a and b buffers. */
extern "C" __global__ __launch_bounds__(256) void split_pair_rows(const float *ab,
								   float       *a,
								   float       *b,
								   uint32_t     n_tokens,
								   uint32_t     a_dim,
								   uint32_t     b_dim)
{
	const uint64_t gid     = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t row_dim = static_cast<uint64_t>(a_dim) + static_cast<uint64_t>(b_dim);
	const uint64_t total   = static_cast<uint64_t>(n_tokens) * row_dim;
	if (gid >= total)
		return;
	const uint64_t t   = gid / row_dim;
	const uint64_t col = gid - t * row_dim;
	const float    val = ab[gid];
	if (col < a_dim) {
		a[t * static_cast<uint64_t>(a_dim) + col] = val;
	} else {
		b[t * static_cast<uint64_t>(b_dim) + (col - a_dim)] = val;
	}
}

__device__ __forceinline__ void rope_apply_pair(float   *vec,
						uint32_t t,
						uint32_t h,
						uint32_t i,
						uint32_t pos,
						uint32_t n_heads,
						uint32_t head_dim,
						uint32_t rotary_dim,
						const float *inv_freq,
						float    mscale,
						uint32_t rope_neox)
{
	const uint32_t half_r = rotary_dim >> 1;
	const float ang = static_cast<float>(pos) * inv_freq[i];
	const float c   = cosf(ang) * mscale;
	const float s   = sinf(ang) * mscale;

	const uint64_t base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
			       static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
	const uint32_t idx0 = (rope_neox != 0u) ? i : (2u * i);
	const uint32_t idx1 = (rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

__device__ __forceinline__ void rope_apply_impl(float   *vec,
						uint32_t n_tokens,
						uint32_t n_heads,
						uint32_t head_dim,
						uint32_t rotary_dim,
						uint32_t pos,
						const float *inv_freq,
						float    mscale,
						uint32_t rope_neox)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t half_r = rotary_dim >> 1;
	const uint32_t total  = n_tokens * n_heads * half_r;
	if (gid >= total)
		return;

	const uint32_t i  = gid % half_r;
	const uint32_t th = gid / half_r;
	const uint32_t t  = th / n_heads;
	const uint32_t h  = th % n_heads;

	rope_apply_pair(vec, t, h, i, pos + t, n_heads, head_dim, rotary_dim, inv_freq, mscale, rope_neox);
}

extern "C" __global__ __launch_bounds__(256) void rope_apply(float   *vec,
				      uint32_t n_tokens,
				      uint32_t n_heads,
				      uint32_t head_dim,
				      uint32_t rotary_dim,
				      uint32_t pos,
				      const float *inv_freq,
						float    mscale,
				      uint32_t rope_neox)
{
	rope_apply_impl(vec, n_tokens, n_heads, head_dim, rotary_dim, pos, inv_freq, mscale, rope_neox);
}

/* rope_apply_ind: rope_apply for a HIP Graph decode replay. The RoPE position is read from
 * d_step_args[DECODE_STEP_ARG_ROPE_POS] (device-resident DecodeStepArgs) instead of a launch scalar;
 * KV writes of the same step keep reading d_step_args[DECODE_STEP_ARG_POS]. */
extern "C" __global__ __launch_bounds__(256) void rope_apply_ind(float          *vec,
					  const uint32_t *d_step_args,
					  uint32_t        n_tokens,
					  uint32_t        n_heads,
					  uint32_t        head_dim,
					  uint32_t        rotary_dim,
					  const float    *inv_freq,
					  float           mscale,
					  uint32_t        rope_neox)
{
	rope_apply_impl(vec, n_tokens, n_heads, head_dim, rotary_dim, d_step_args[DECODE_STEP_ARG_ROPE_POS],
			inv_freq, mscale, rope_neox);
}

/* rope_apply_mrope: 3D MRoPE prefill rotation. pos3 is [n_tokens, 3] = (t, h, w) per token; rotary pair i uses
 * coordinate axis_lut[i] (vision_build_mrope_axis_lut). Negative coordinates clamp to 0. */
extern "C" __global__ __launch_bounds__(256) void rope_apply_mrope(float         *vec,
								   const int32_t *pos3,
								   const uint8_t *axis_lut,
								   uint32_t       n_tokens,
								   uint32_t       n_heads,
								   uint32_t       head_dim,
								   uint32_t       rotary_dim,
								   const float   *inv_freq,
								   float          mscale,
								   uint32_t       rope_neox)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t half_r = rotary_dim >> 1;
	const uint32_t total  = n_tokens * n_heads * half_r;
	if (gid >= total)
		return;

	const uint32_t i  = gid % half_r;
	const uint32_t th = gid / half_r;
	const uint32_t t  = th / n_heads;
	const uint32_t h  = th % n_heads;

	const int32_t p = pos3[static_cast<uint64_t>(t) * 3u + axis_lut[i]];
	rope_apply_pair(vec, t, h, i, static_cast<uint32_t>(p > 0 ? p : 0), n_heads, head_dim, rotary_dim,
			inv_freq, mscale, rope_neox);
}

/* inject_hidden_rows: hidden[rows[r]][c * d + i] = emb[r * d + i] for every residual stream c < hc (the visual
 * embedding is broadcast across hc_mult streams). Row indices must be unique. Thread per (r, c, i). */
extern "C" __global__ __launch_bounds__(256) void inject_hidden_rows(float          *hidden,
								     const uint32_t *rows,
								     const float    *emb,
								     uint32_t        n_rows,
								     uint32_t        d,
								     uint32_t        hc)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_rows) * hc * d;
	if (gid >= total)
		return;
	const uint32_t i = static_cast<uint32_t>(gid % d);
	const uint64_t q = gid / d;
	const uint32_t c = static_cast<uint32_t>(q % hc);
	const uint32_t r = static_cast<uint32_t>(q / hc);
	hidden[(static_cast<uint64_t>(rows[r]) * hc + c) * d + i] = emb[static_cast<uint64_t>(r) * d + i];
}

/* add_hidden_rows: as inject_hidden_rows but accumulating (Qwen3-VL DeepStack residual). */
extern "C" __global__ __launch_bounds__(256) void add_hidden_rows(float          *hidden,
								  const uint32_t *rows,
								  const float    *emb,
								  uint32_t        n_rows,
								  uint32_t        d,
								  uint32_t        hc)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_rows) * hc * d;
	if (gid >= total)
		return;
	const uint32_t i = static_cast<uint32_t>(gid % d);
	const uint64_t q = gid / d;
	const uint32_t c = static_cast<uint32_t>(q % hc);
	const uint32_t r = static_cast<uint32_t>(q / hc);
	hidden[(static_cast<uint64_t>(rows[r]) * hc + c) * d + i] += emb[static_cast<uint64_t>(r) * d + i];
}

extern "C" __global__ __launch_bounds__(256) void rope_apply_batched(float          *vec,
					      const uint32_t *positions,
					      uint32_t        n_items,
					      uint32_t        n_heads,
					      uint32_t        head_dim,
					      uint32_t        rotary_dim,
					      const float    *inv_freq,
					  float           mscale,
					      uint32_t        rope_neox)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t half_r = rotary_dim >> 1;
	const uint32_t total  = n_items * n_heads * half_r;
	if (gid >= total)
		return;

	const uint32_t i  = gid % half_r;
	const uint32_t th = gid / half_r;
	const uint32_t t  = th / n_heads;
	const uint32_t h  = th % n_heads;

	rope_apply_pair(vec, t, h, i, positions[t], n_heads, head_dim, rotary_dim, inv_freq, mscale, rope_neox);
}

/* Position-dependent Q temperature scaling (Llama 4 NoPE layers & Mistral 3):
 *   tau(pos) = 1.0 + attn_temp_scale * log1p(floor((pos + attn_temp_pos_offset) / attn_temp_floor_scale)) */
__device__ __forceinline__ float attn_temp_multiplier_dev(uint32_t pos,
							  float    attn_temp_scale,
							  float    attn_temp_floor_scale,
							  float    attn_temp_pos_offset)
{
	if (attn_temp_scale <= 0.0f || attn_temp_floor_scale <= 0.0f)
		return 1.0f;
	const float bucket =
		floorf((static_cast<float>(pos) + attn_temp_pos_offset) / attn_temp_floor_scale);
	return 1.0f + attn_temp_scale * log1pf(bucket);
}

extern "C" __global__ __launch_bounds__(256) void q_temp_scale(float          *q,
								const uint32_t *positions,
								uint32_t        n_tokens,
								uint32_t        n_heads,
								uint32_t        head_dim,
								uint32_t        pos_base,
								uint32_t        is_batched,
								float           attn_temp_scale,
								float           attn_temp_floor_scale,
								float           attn_temp_pos_offset)
{
	const uint64_t gid       = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t row_elems = static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(head_dim);
	const uint64_t total     = static_cast<uint64_t>(n_tokens) * row_elems;
	if (gid >= total)
		return;
	const uint32_t t = static_cast<uint32_t>(gid / row_elems);
	const uint32_t p = (is_batched != 0u) ? positions[t] : (pos_base + t);
	q[gid] *= attn_temp_multiplier_dev(p, attn_temp_scale, attn_temp_floor_scale,
					   attn_temp_pos_offset);
}

extern "C" __global__ __launch_bounds__(256) void q_temp_scale_ind(float          *q,
								    const uint32_t *d_step_args,
								    uint32_t        n_tokens,
								    uint32_t        n_heads,
								    uint32_t        head_dim,
								    float           attn_temp_scale,
								    float           attn_temp_floor_scale,
								    float           attn_temp_pos_offset)
{
	const uint64_t gid       = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t row_elems = static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(head_dim);
	const uint64_t total     = static_cast<uint64_t>(n_tokens) * row_elems;
	if (gid >= total)
		return;
	const uint32_t t = static_cast<uint32_t>(gid / row_elems);
	const uint32_t p = d_step_args[DECODE_STEP_ARG_POS] + t;
	q[gid] *= attn_temp_multiplier_dev(p, attn_temp_scale, attn_temp_floor_scale,
					   attn_temp_pos_offset);
}

extern "C" __global__ __launch_bounds__(256) void kv_cache_write(const float *k_in,
					  const float *v_in,
					  uint16_t    *k_cache,
					  uint16_t    *v_cache,
					  uint32_t     n_tokens,
					  uint32_t     n_kv_heads,
					  uint32_t     head_dim,
					  uint32_t     pos)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t stride = n_kv_heads * head_dim;
	const uint32_t total  = n_tokens * stride;
	if (gid >= total)
		return;

	const uint32_t t   = gid / stride;
	const uint32_t rem = gid % stride;
	const uint64_t dst = static_cast<uint64_t>(pos + t) * static_cast<uint64_t>(stride) +
			     static_cast<uint64_t>(rem);
	k_cache[dst] = f32_to_f16_bits(k_in[gid]);
	v_cache[dst] = f32_to_f16_bits(v_in[gid]);
}

#endif /* CINDER_HIP_NORM_ROPE_HIP */
