/*
 * Cinder: kernels/hip/models/qwen4_mhc_ops.hip
 *
 * Qwen4Exp mHC (Low-Rank Hyper-Connections) kernels for HIP/CUDA.
 */
#ifndef CINDER_HIP_QWEN4_MHC_OPS_HIP
#define CINDER_HIP_QWEN4_MHC_OPS_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 11. Qwen4Exp mHC (Low-Rank Hyper-Connections) Kernels                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void mhc_broadcast_embed(const float *emb,
					       float       *res_hc,
					       uint32_t     n_tokens,
					       uint32_t     hc_mult,
					       uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * hc_mult * d_model;
	if (gid >= total)
		return;
	const uint32_t d  = gid % d_model;
	const uint32_t tc = gid / d_model;
	const uint32_t t  = tc / hc_mult;
	res_hc[gid] = emb[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + static_cast<uint64_t>(d)];
}

extern "C" __global__ __launch_bounds__(256) void mhc_rmsnorm(const float *res_hc,
				       const float *w_norm,
				       float       *xn,
				       uint32_t     n_tokens,
				       uint32_t     hc_mult,
				       uint32_t     d_model,
				       float        eps,
				       uint32_t     x_elem_offset)
{
	const uint32_t row     = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (row >= n_tokens * hc_mult)
		return;

	const uint32_t c = row % hc_mult;
	const float *xr = res_hc + static_cast<uint64_t>(x_elem_offset) +
			  static_cast<uint64_t>(row) * static_cast<uint64_t>(d_model);
	const float *wr = w_norm + static_cast<uint64_t>(c) * static_cast<uint64_t>(d_model);
	float       *yr = xn + static_cast<uint64_t>(row) * static_cast<uint64_t>(d_model);

	float ss = 0.0f;
	for (uint32_t i = tid; i < d_model; i += tg_size) {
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
			sh_sum[0] = rsqrtf(val / static_cast<float>(d_model) + eps);
	}
	__syncthreads();

	const float inv = sh_sum[0];
	for (uint32_t i = tid; i < d_model; i += tg_size)
		yr[i] = xr[i] * inv * wr[i];
}

extern "C" __global__ __launch_bounds__(256) void mhc_split_scale_silu(const float *fused,
						float       *lo,
						float       *inject,
						uint32_t     n_tokens,
						uint32_t     low_rank,
						uint32_t     hc_mult,
						uint32_t     is_fused,
						uint32_t     has_inject)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	const float inv_hc = 1.0f / static_cast<float>(hc_mult);
	if (is_fused != 0u) {
		const uint32_t row_w = low_rank + hc_mult;
		const uint32_t total = n_tokens * row_w;
		if (gid >= total)
			return;
		const uint32_t t = gid / row_w;
		const uint32_t c = gid % row_w;
		const float v = fused[gid] * inv_hc;
		if (c < low_rank)
			lo[static_cast<uint64_t>(t) * low_rank + c] = silu_f32(v);
		else if (has_inject != 0u)
			inject[static_cast<uint64_t>(t) * hc_mult + (c - low_rank)] = v;
	} else {
		const uint32_t n_lo = n_tokens * low_rank;
		const uint32_t n_in = (has_inject != 0u) ? (n_tokens * hc_mult) : 0u;
		if (gid < n_lo)
			lo[gid] = silu_f32(lo[gid] * inv_hc);
		else if (gid < n_lo + n_in)
			inject[gid - n_lo] *= inv_hc;
	}
}

extern "C" __global__ __launch_bounds__(256) void mhc_mix_gated(const float *xn,
					 const float *gate,
					 float       *mixed,
					 uint32_t     n_tokens,
					 uint32_t     hc_mult,
					 uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * d_model;
	if (gid >= total)
		return;

	const uint32_t t = gid / d_model;
	const uint32_t d = gid % d_model;
	const uint64_t t_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) *
				static_cast<uint64_t>(d_model) + static_cast<uint64_t>(d);
	float acc = 0.0f;
	for (uint32_t c = 0u; c < hc_mult; c++) {
		const uint64_t idx = t_base + static_cast<uint64_t>(c) * static_cast<uint64_t>(d_model);
		acc = fmaf(xn[idx], sigmoid_f32(gate[idx]), acc);
	}
	mixed[gid] = acc / static_cast<float>(hc_mult);
}

extern "C" __global__ __launch_bounds__(256) void mhc_post_combine(float       *res_hc,
					    const float *block_out,
					    const float *inject,
					    uint32_t     n_tokens,
					    uint32_t     hc_mult,
					    uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * hc_mult * d_model;
	if (gid >= total)
		return;

	const uint32_t d  = gid % d_model;
	const uint32_t tc = gid / d_model;
	const uint32_t t  = tc / hc_mult;
	const float scale = 2.0f * sigmoid_f32(inject[tc]);
	res_hc[gid] = fmaf(scale, block_out[static_cast<uint64_t>(t) * d_model + d], res_hc[gid]);
}

extern "C" __global__ __launch_bounds__(256) void mhc_mean_collapse(const float *res_hc,
					     float       *out,
					     uint32_t     n_tokens,
					     uint32_t     hc_mult,
					     uint32_t     d_model)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * d_model;
	if (gid >= total)
		return;
	const uint32_t t = gid / d_model;
	const uint32_t d = gid % d_model;
	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(hc_mult) *
			      static_cast<uint64_t>(d_model) + static_cast<uint64_t>(d);
	float acc = 0.0f;
	for (uint32_t c = 0u; c < hc_mult; c++)
		acc += res_hc[base + static_cast<uint64_t>(c) * static_cast<uint64_t>(d_model)];
	out[gid] = acc / static_cast<float>(hc_mult);
}

#endif /* CINDER_HIP_QWEN4_MHC_OPS_HIP */
