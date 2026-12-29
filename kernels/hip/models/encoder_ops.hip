/*
 * Cinder: engine/kernels/encoder_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 kernels of the dedicated embedding / bidirectional
 * encoder family (BERT, XLM-RoBERTa / BGE-M3, ModernBERT, bidirectional EmbeddingGemma). They match the FP32
 * numerical contract of CpuRefBackend (engine/backend_cpu.cpp run_bidir_layer_cpu):
 *
 *   layernorm_rows_f32       per-row LayerNorm (mean / variance, optional weight and bias), in-place safe
 *   layernorm_heads_2d_f32   per-head no-bias LayerNorm with 2D [n_heads, head_dim] weight, in-place safe
 *   gelu_rows_f32            elementwise GELU (mode 0: exact erff, 1: tanh approximation, 2: SiLU)
 *   geglu_mul_rows_f32       act(gate) * up for split [gate | up] buffers or the fused [N, 2 * d_ff] gate_up layout
 *   add_pos_type_embed_f32   h = h * embed_scale + pos_embd[pos_offset + t] + token_type_embd[type_id]
 *   bidir_gqa_attention_f32  full or symmetric sliding-window bidirectional GQA attention, online FP32 softmax
 *
 * Dependencies: #included by r9700_ops.hip after the quantization kernels; consumes hip_common.hip only
 * (wave32_sum / wave32_max / wave32_sum_all reductions). Matrix projections of the encoder layers go through the
 * quantization registry like every other layer, never through this file.
 *
 * Hardware invariants: no atomics of any kind (zero PCIe atomics on host-mapped memory), all reductions are wave32
 * shuffles plus static LDS, all kernels are extern "C" with plain scalar / pointer arguments.
 */

#ifndef CINDER_ENCODER_OPS_HIP
#define CINDER_ENCODER_OPS_HIP

#include "hip/core/hip_common.hip"

/* Maximum head_dim served by bidir_gqa_attention_f32 (each lane keeps head_dim / 32 accumulators). */
#define ENC_ATTN_MAX_HEAD_DIM 256u
#define ENC_ATTN_DIMS_PER_LANE (ENC_ATTN_MAX_HEAD_DIM / 32u)
#define ENC_ATTN_WAVES 4u

/* Block-wide sum, result broadcast to every thread. Requires blockDim.x to be a multiple of 32 and <= 1024. */
__device__ __forceinline__ float enc_block_sum_all(float v, float *sh)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;

	v = wave32_sum(v);
	if (lane == 0u)
		sh[warp] = v;
	__syncthreads();
	float total = 0.0f;
	for (uint32_t w = 0u; w < n_warps; w++)
		total += sh[w];
	__syncthreads();
	return total;
}

__device__ __forceinline__ float enc_act(float x, uint32_t mode)
{
	if (mode == 0u) {
		const float kInvSqrt2 = 0.70710678118654752440f;
		return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
	}
	if (mode == 1u) {
		const float kSqrt2OverPi = 0.7978845608028654f;
		const float inner        = kSqrt2OverPi * (x + 0.044715f * x * x * x);
		return 0.5f * x * (1.0f + tanhf(inner));
	}
	return silu_f32(x);
}

/* -------------------------------------------------------------------------- */
/* layernorm_rows_f32                                                         */
/*   Grid: (n_rows, 1, 1), Block: (256, 1, 1). out may alias x. bias optional. */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void layernorm_rows_f32(const float *x,
								      const float *w,
								      const float *bias,
								      float       *out,
								      uint32_t     n_rows,
								      uint32_t     dim,
								      float        eps)
{
	const uint32_t row = blockIdx.x;
	if (row >= n_rows)
		return;

	__shared__ float sh[32];
	const uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(dim);
	const float   *xr   = x + base;
	float         *yr   = out + base;

	float s = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
		s += xr[i];
	const float mean = enc_block_sum_all(s, sh) / static_cast<float>(dim);

	float q = 0.0f;
	for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
		const float d = xr[i] - mean;
		q = fmaf(d, d, q);
	}
	const float inv = rsqrtf(enc_block_sum_all(q, sh) / static_cast<float>(dim) + eps);

	for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
		float y = (xr[i] - mean) * inv;
		if (w)
			y *= w[i];
		if (bias)
			y += bias[i];
		yr[i] = y;
	}
}

/* -------------------------------------------------------------------------- */
/* layernorm_heads_2d_f32                                                     */
/*   In-place per-head no-bias LayerNorm with 2D [n_heads, head_dim] weight.  */
/*   Grid: (n_tokens * n_heads, 1, 1), Block: (256, 1, 1).                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void layernorm_heads_2d_f32(float       *x,
									 const float *w,
									 uint32_t     n_tokens,
									 uint32_t     n_heads,
									 uint32_t     head_dim,
									 float        eps)
{
	const uint32_t row        = blockIdx.x;
	const uint64_t total_rows = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(n_heads);
	if (static_cast<uint64_t>(row) >= total_rows || n_heads == 0u || head_dim == 0u)
		return;

	const uint32_t h  = row % n_heads;
	__shared__ float sh[32];
	float       *xr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(head_dim);
	const float *wh = w + static_cast<uint64_t>(h) * static_cast<uint64_t>(head_dim);

	float s = 0.0f;
	for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x)
		s += xr[i];
	const float mean = enc_block_sum_all(s, sh) / static_cast<float>(head_dim);

	float q = 0.0f;
	for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
		const float d = xr[i] - mean;
		q             = fmaf(d, d, q);
	}
	const float inv = rsqrtf(enc_block_sum_all(q, sh) / static_cast<float>(head_dim) + eps);

	for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x)
		xr[i] = (xr[i] - mean) * inv * wh[i];
}

/* -------------------------------------------------------------------------- */
/* gelu_rows_f32: in-place elementwise activation (0 exact GELU, 1 tanh GELU, 2 SiLU) */
/*   Grid: (ceil(count / 256), 1, 1), Block: (256, 1, 1)                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void gelu_rows_f32(float *x, uint32_t count, uint32_t mode)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	x[gid] = enc_act(x[gid], mode);
}

/* -------------------------------------------------------------------------- */
/* geglu_mul_rows_f32: out[r][j] = act(gate[r][j]) * up[r][j]                 */
/*   fused == 0: gate and up are separate [n_rows, d_ff] buffers.             */
/*   fused != 0: gate points at a [n_rows, 2 * d_ff] gate_up buffer (gate | up per row); up is ignored. */
/*   out may alias gate (split) or be a separate [n_rows, d_ff] buffer.       */
/*   Grid: (ceil(n_rows * d_ff / 256), 1, 1), Block: (256, 1, 1)              */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void geglu_mul_rows_f32(const float *gate,
								      const float *up,
								      float       *out,
								      uint32_t     n_rows,
								      uint32_t     d_ff,
								      uint32_t     fused,
								      uint32_t     mode)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_rows) * d_ff;
	if (gid >= total)
		return;
	const uint64_t r = gid / d_ff;
	const uint64_t j = gid - r * d_ff;
	float g, u;
	if (fused != 0u) {
		const float *row = gate + r * 2u * d_ff;
		g = row[j];
		u = row[d_ff + j];
	} else {
		g = gate[gid];
		u = up[gid];
	}
	out[gid] = enc_act(g, mode) * u;
}

/* -------------------------------------------------------------------------- */
/* add_pos_type_embed_f32: h[t] = h[t] * embed_scale + pos_embd[pos_offset + t] + token_type_embd[type_ids[t]] */
/*   pos_embd / token_type_embd / type_ids are optional (a null type_ids selects type 0). Tables are F32 [rows][dim]. */
/*   Grid: (ceil(n_tokens * dim / 256), 1, 1), Block: (256, 1, 1)             */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void add_pos_type_embed_f32(float         *h,
									  const float   *pos_embd,
									  const float   *type_embd,
									  const int32_t *type_ids,
									  uint32_t       n_tokens,
									  uint32_t       dim,
									  uint32_t       pos_offset,
									  float          embed_scale)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * dim;
	if (gid >= total)
		return;
	const uint32_t t = static_cast<uint32_t>(gid / dim);
	const uint32_t c = static_cast<uint32_t>(gid - static_cast<uint64_t>(t) * dim);

	float v = h[gid];
	if (embed_scale != 1.0f)
		v *= embed_scale;
	if (pos_embd)
		v += pos_embd[static_cast<uint64_t>(pos_offset + t) * dim + c];
	if (type_embd) {
		const int32_t tid = type_ids ? type_ids[t] : 0;
		v += type_embd[static_cast<uint64_t>(tid) * dim + c];
	}
	h[gid] = v;
}

/* -------------------------------------------------------------------------- */
/* bidir_gqa_attention_f32                                                    */
/*   q   [n_tokens, n_heads * head_dim], k / v [n_tokens, n_kv_heads * head_dim], out [n_tokens, n_heads * head_dim]. */
/*   Query row q attends to keys [k_start, k_end]: all of [0, n_tokens) for swa_radius == 0, otherwise */
/*   |q - key| <= swa_radius. head h reads KV head h / (n_heads / n_kv_heads).    */
/*   Grid: (n_tokens, n_heads, 1), Block: (128, 1, 1) = 4 waves. Each wave walks a strided subset of the keys with */
/*   an online (max, sum, accumulator) softmax, lanes own head_dim / 32 output dims; the four partials merge in LDS. */
/*   head_dim <= 256.                                                         */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void bidir_gqa_attention_f32(const float *q,
									   const float *k,
									   const float *v,
									   float       *out,
									   uint32_t     n_tokens,
									   uint32_t     n_heads,
									   uint32_t     n_kv_heads,
									   uint32_t     head_dim,
									   float        scale,
									   uint32_t     swa_radius)
{
	const uint32_t qt = blockIdx.x;
	const uint32_t h  = blockIdx.y;
	if (qt >= n_tokens || h >= n_heads || head_dim > ENC_ATTN_MAX_HEAD_DIM)
		return;
	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t kvh  = h / (n_heads / n_kv_heads);

	const uint32_t k_start = (swa_radius > 0u && qt > swa_radius) ? (qt - swa_radius) : 0u;
	const uint32_t k_end   = (swa_radius > 0u) ? min(n_tokens - 1u, qt + swa_radius) : (n_tokens - 1u);

	const uint64_t q_stride  = static_cast<uint64_t>(n_heads) * head_dim;
	const uint64_t kv_stride = static_cast<uint64_t>(n_kv_heads) * head_dim;
	const float   *qh        = q + static_cast<uint64_t>(qt) * q_stride + static_cast<uint64_t>(h) * head_dim;

	float qreg[ENC_ATTN_DIMS_PER_LANE];
	float acc[ENC_ATTN_DIMS_PER_LANE];
#pragma unroll
	for (uint32_t j = 0u; j < ENC_ATTN_DIMS_PER_LANE; j++) {
		const uint32_t d = lane + 32u * j;
		qreg[j]          = (d < head_dim) ? qh[d] : 0.0f;
		acc[j]           = 0.0f;
	}

	float m = -INFINITY;
	float l = 0.0f;
	for (uint32_t kt = k_start + warp; kt <= k_end; kt += ENC_ATTN_WAVES) {
		const float *kr = k + static_cast<uint64_t>(kt) * kv_stride + static_cast<uint64_t>(kvh) * head_dim;
		const float *vr = v + static_cast<uint64_t>(kt) * kv_stride + static_cast<uint64_t>(kvh) * head_dim;

		float dot = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < ENC_ATTN_DIMS_PER_LANE; j++) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim)
				dot = fmaf(qreg[j], kr[d], dot);
		}
		const float s = wave32_sum_all(dot) * scale;

		const float m_new = fmaxf(m, s);
		const float alpha = expf(m - m_new); /* 0 on the first key (m == -inf) */
		const float p     = expf(s - m_new);
		l                 = l * alpha + p;
#pragma unroll
		for (uint32_t j = 0u; j < ENC_ATTN_DIMS_PER_LANE; j++) {
			const uint32_t d = lane + 32u * j;
			if (d < head_dim)
				acc[j] = acc[j] * alpha + p * vr[d];
		}
		m = m_new;
	}

	__shared__ float sh_m[ENC_ATTN_WAVES];
	__shared__ float sh_l[ENC_ATTN_WAVES];
	__shared__ float sh_acc[ENC_ATTN_WAVES][ENC_ATTN_MAX_HEAD_DIM];
	if (lane == 0u) {
		sh_m[warp] = m;
		sh_l[warp] = l;
	}
#pragma unroll
	for (uint32_t j = 0u; j < ENC_ATTN_DIMS_PER_LANE; j++) {
		const uint32_t d = lane + 32u * j;
		if (d < head_dim)
			sh_acc[warp][d] = acc[j];
	}
	__syncthreads();

	float m_all = -INFINITY;
	for (uint32_t w = 0u; w < ENC_ATTN_WAVES; w++)
		m_all = fmaxf(m_all, sh_m[w]);

	float l_all = 0.0f;
	float wgt[ENC_ATTN_WAVES];
	for (uint32_t w = 0u; w < ENC_ATTN_WAVES; w++) {
		wgt[w] = (sh_m[w] == -INFINITY) ? 0.0f : expf(sh_m[w] - m_all);
		l_all += sh_l[w] * wgt[w];
	}
	const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

	float *oh = out + static_cast<uint64_t>(qt) * q_stride + static_cast<uint64_t>(h) * head_dim;
	for (uint32_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
		float a = 0.0f;
		for (uint32_t w = 0u; w < ENC_ATTN_WAVES; w++)
			a += sh_acc[w][d] * wgt[w];
		oh[d] = a * inv_l;
	}
}

#endif /* CINDER_ENCODER_OPS_HIP */
