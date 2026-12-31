/*
 * Cinder: kernels/hip/core/hip_elementwise.hip
 *
 * Elementwise activations, residual/copy/concat, and zero-copy FP16 wire conversion kernels.
 */
#ifndef CINDER_HIP_ELEMENTWISE_HIP
#define CINDER_HIP_ELEMENTWISE_HIP

#include "hip/core/hip_common.hip"

/* 6 & 7. Elementwise helpers: swiglu_mul, add_residual, zero_f32, concat_2d  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void swiglu_mul(const float *gate,
				      const float *up,
				      float       *out,
				      uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	out[gid] = silu_f32(gate[gid]) * up[gid];
}

__device__ __forceinline__ float gpt_oss_swiglu_dev(float g,
						    float u,
						    float limit,
						    float alpha,
						    float up_bias)
{
	if (limit > 0.0f) {
		if (g > limit)
			g = limit;
		if (u > limit)
			u = limit;
		else if (u < -limit)
			u = -limit;
	}
	const float sig = 1.0f / (1.0f + expf(-alpha * g));
	return (g * sig) * (u + up_bias);
}

extern "C" __global__ __launch_bounds__(256) void gpt_oss_swiglu(const float *gate,
								  const float *up,
								  float       *out,
								  uint32_t     count,
								  float        limit,
								  float        alpha,
								  float        up_bias)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	out[gid] = gpt_oss_swiglu_dev(gate[gid], up[gid], limit, alpha, up_bias);
}

extern "C" __global__ __launch_bounds__(256) void gpt_oss_swiglu_fused(const float *gu,
									float       *out,
									uint32_t     n_rows,
									uint32_t     d_ff,
									float        limit,
									float        alpha,
									float        up_bias,
									uint32_t     interleaved)
{
	const uint32_t r = blockIdx.y;
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (r >= n_rows || i >= d_ff)
		return;
	const float *row = gu + static_cast<uint64_t>(r) * 2ull * static_cast<uint64_t>(d_ff);
	const float  g   = (interleaved != 0u) ? row[2u * i] : row[i];
	const float  u   = (interleaved != 0u) ? row[2u * i + 1u] : row[d_ff + i];
	out[static_cast<uint64_t>(r) * d_ff + i] =
		gpt_oss_swiglu_dev(g, u, limit, alpha, up_bias);
}

__device__ __forceinline__ float gelu_tanh_dev(float x)
{
	const float inner = 0.7978845608028654f * fmaf(0.044715f * x, x * x, x);
	return 0.5f * x * (1.0f + tanhf(inner));
}

/* Gemma GeGLU: out = gelu_tanh(gate) * up. */
extern "C" __global__ __launch_bounds__(256) void geglu_mul(const float *gate,
				     const float *up,
				     float       *out,
				     uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	out[gid] = gelu_tanh_dev(gate[gid]) * up[gid];
}

/* Gemma 4 token PLE: gate[t, j] = gelu_tanh(gate[t, j]) * ple[t, local_idx, j]. */
extern "C" __global__ __launch_bounds__(256) void gelu_tanh_mul(float       *gate,
					 const float *ple,
					 uint32_t     n_tokens,
					 uint32_t     ple_dim,
					 uint32_t     n_local,
					 uint32_t     local_idx)
{
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(ple_dim);
	if (gid >= total)
		return;
	const uint64_t t   = gid / ple_dim;
	const uint64_t j   = gid - t * ple_dim;
	const uint64_t pid = (t * static_cast<uint64_t>(n_local) + local_idx) *
			     static_cast<uint64_t>(ple_dim) + j;
	gate[gid] = gelu_tanh_dev(gate[gid]) * ple[pid];
}

/* In-place x[i] *= scale (Gemma embedding scale). */
extern "C" __global__ __launch_bounds__(256) void vec_scale(float *x, uint64_t count, float scale)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	x[gid] *= scale;
}

/* In-place x[i] = cap * tanh(x[i] / cap) (Gemma final logit soft-cap). */
extern "C" __global__ __launch_bounds__(256) void logit_softcap(float *x, uint64_t count, float cap)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	x[gid] = cap * tanhf(x[gid] / cap);
}

extern "C" __global__ __launch_bounds__(256) void add_residual(float       *h,
					const float *x,
					uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	h[gid] += x[gid];
}

extern "C" __global__ __launch_bounds__(256) void zero_f32(float   *dst,
				    uint32_t count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[gid] = 0.0f;
}

extern "C" __global__ __launch_bounds__(256) void concat_2d(const float *a,
				     const float *b,
				     float       *out,
				     uint32_t     n_tokens,
				     uint32_t     dim_a,
				     uint32_t     dim_b)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t row_w = dim_a + dim_b;
	const uint32_t total = n_tokens * row_w;
	if (gid >= total)
		return;
	const uint32_t t = gid / row_w;
	const uint32_t c = gid % row_w;
	if (c < dim_a)
		out[gid] = a[static_cast<uint64_t>(t) * static_cast<uint64_t>(dim_a) + static_cast<uint64_t>(c)];
	else
		out[gid] = b[static_cast<uint64_t>(t) * static_cast<uint64_t>(dim_b) + static_cast<uint64_t>(c - dim_a)];
}

/* -------------------------------------------------------------------------- */

/* -------------------------------------------------------------------------- */
/* 9. Zero-copy wire conversion directly against shared Stage 2a r9700_gpuva  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void pack_fp32_to_fp16(const float *src,
					     uint16_t    *dst,
					     uint64_t     half_offset,
					     uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[half_offset + static_cast<uint64_t>(gid)] = f32_to_f16_bits(src[gid]);
}

extern "C" __global__ __launch_bounds__(256) void unpack_fp16_to_fp32(const uint16_t *src,
					       float          *dst,
					       uint64_t        half_offset,
					       uint32_t        count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[gid] = f16_bits_to_f32(src[half_offset + static_cast<uint64_t>(gid)]);
}

extern "C" __global__ __launch_bounds__(256) void add_fp16_to_fp32(const uint16_t *src,
					    float          *dst,
					    uint64_t        half_offset,
					    uint32_t        count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[gid] += f16_bits_to_f32(src[half_offset + static_cast<uint64_t>(gid)]);
}

#endif /* CINDER_HIP_ELEMENTWISE_HIP */
