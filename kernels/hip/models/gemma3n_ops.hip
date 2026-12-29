/*
 * Cinder: engine/kernels/gemma3n_ops.hip
 *
 * Google Gemma 3n text kernels for the R9700 (gfx1201, Wave32) and CUDA backends: AltUp (predict / correct over
 * altup_num_inputs residual streams), Laurel low-rank residual, token-PLE injection into the inactive streams and the
 * Gaussian Top-K activation-sparse GeGLU. Every projection (altup_proj, altup_unembd_proj, altup_router, laurel_l /
 * laurel_r) stays a quant-registry matmul; these kernels hold only the element-wise / row-reduction glue between them.
 *
 * Numerics follow engine/backend_cpu.cpp (altup_expand_rows, altup_unembed_rows, run_gemma3n_layer and the sparse
 * branch of run_swiglu_ffn). One workgroup (256 threads) owns one token row; every reduction is a wave32_sum plus a
 * shared-memory fold, so there are no raw shuffles, no atomics and no scratch (all indexing is by loop-carried values,
 * all shared arrays are static and tiny). The residual state is [n_tokens][p * d_model]: stream s of a token starts at
 * s * d_model.
 *
 * Included by r9700_ops.hip; depends only on hip_common.hip.
 */
#ifndef CINDER_GEMMA3N_OPS_HIP
#define CINDER_GEMMA3N_OPS_HIP

#include "hip/core/hip_common.hip"

/* altup_num_inputs <= 16 (ModelConfig::has_altup), so the p x p coefficient matrix has at most 256 entries. */
#define kGemma3nMaxStreams 16u

/* Sum of v over the 256-thread workgroup, broadcast to every thread; sh must hold 32 floats. */
__device__ __forceinline__ float gemma3n_block_sum(float v, float *sh)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	v                      = wave32_sum(v);
	__syncthreads(); /* the previous reduction's readers are done with sh */
	if (lane == 0u)
		sh[warp] = v;
	__syncthreads();
	float total = 0.0f;
	for (uint32_t w = 0u; w < n_warps; w++)
		total += sh[w];
	return total;
}

__device__ __forceinline__ float gemma3n_gelu_tanh(float x)
{
	const float inner = 0.7978845608028654f * fmaf(0.044715f * x, x * x, x);
	return 0.5f * x * (1.0f + tanhf(inner));
}

/* -------------------------------------------------------------------------- */
/* 1. Strided stream copy                                                     */
/* -------------------------------------------------------------------------- */

/*
 * dst[row(r)][dst_off + i] = src[r][src_off + i] * (col_scale ? col_scale[i] : 1) for r < n, i < d, where
 * row(r) = dst_rows ? dst_rows[r] : r and a row of src / dst is src_stride / dst_stride floats wide.
 * Extracts one residual stream into a contiguous [n][d] buffer (src_stride = p * d), writes one back
 * (dst_stride = p * d), and scatters injected rows (dst_rows). Grid: (n, 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void altup_extract_stream_f32(const float    *src,
									   float          *dst,
									   const uint32_t *dst_rows,
									   const float    *col_scale,
									   uint32_t        n,
									   uint32_t        d,
									   uint32_t        src_stride,
									   uint32_t        src_off,
									   uint32_t        dst_stride,
									   uint32_t        dst_off)
{
	const uint32_t r = blockIdx.x;
	if (r >= n)
		return;
	const uint64_t out_row = (dst_rows != nullptr) ? static_cast<uint64_t>(dst_rows[r]) : static_cast<uint64_t>(r);
	const float   *s       = src + static_cast<uint64_t>(r) * src_stride + src_off;
	float         *o       = dst + out_row * dst_stride + dst_off;
	for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
		const float v = s[i];
		o[i]          = (col_scale != nullptr) ? v * col_scale[i] : v;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. Magnitude-matched stream store / accumulate                             */
/* -------------------------------------------------------------------------- */

/*
 * scale = sqrt(mean(ref^2)) / sqrt(max(mean(proj^2), 1e-5)) per row; then
 *   accumulate == 0: dst[row(r)][dst_off + i] = proj[r][i] * scale             (AltUp input expansion, stream s >= 1)
 *   accumulate != 0: dst[row(r)][dst_off + i] = (dst + proj * scale) * final_scale   (output unembed)
 * ref is the stream-0 row (ref_stride floats wide), proj a contiguous [n][d] matmul output. Grid: (n, 1, 1),
 * Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void altup_mag_norm_store_f32(const float    *ref,
									   const float    *proj,
									   float          *dst,
									   const uint32_t *dst_rows,
									   uint32_t        n,
									   uint32_t        d,
									   uint32_t        ref_stride,
									   uint32_t        dst_stride,
									   uint32_t        dst_off,
									   uint32_t        accumulate,
									   float           final_scale)
{
	__shared__ float sh[32];
	const uint32_t   r = blockIdx.x;
	if (r >= n)
		return;
	const float *rr = ref + static_cast<uint64_t>(r) * ref_stride;
	const float *pr = proj + static_cast<uint64_t>(r) * d;
	float        ss_ref = 0.0f;
	float        ss_prj = 0.0f;
	for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
		const float a = rr[i];
		const float b = pr[i];
		ss_ref        = fmaf(a, a, ss_ref);
		ss_prj        = fmaf(b, b, ss_prj);
	}
	const float inv_d      = 1.0f / static_cast<float>(d);
	const float target_mag = sqrtf(gemma3n_block_sum(ss_ref, sh) * inv_d);
	const float new_mag    = sqrtf(fmaxf(gemma3n_block_sum(ss_prj, sh) * inv_d, 1e-5f));
	const float scale      = target_mag / new_mag;

	const uint64_t out_row = (dst_rows != nullptr) ? static_cast<uint64_t>(dst_rows[r]) : static_cast<uint64_t>(r);
	float         *o       = dst + out_row * dst_stride + dst_off;
	if (accumulate != 0u) {
		for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
			o[i] = fmaf(pr[i], scale, o[i]) * final_scale;
	} else {
		for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
			o[i] = pr[i] * scale;
	}
}

/* -------------------------------------------------------------------------- */
/* 3. AltUp predict                                                           */
/* -------------------------------------------------------------------------- */

/*
 * modalities = tanh(router_logits[row]); raw[c * p + r] = sum_k predict_coef[(c * p + r) * p + k] * modalities[k];
 * pred[c] = h[c] + sum_r raw[c * p + r] * h[r]. router_logits holds the router matmul output [n][p] (the
 * 1 / d-scaled, router-normed active stream); h and pred are [n][p * d]. Grid: (n, 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void altup_predict_mix_f32(const float *h,
									const float *router_logits,
									const float *predict_coef,
									float       *pred,
									uint32_t     n,
									uint32_t     d,
									uint32_t     p)
{
	__shared__ float sh_mod[kGemma3nMaxStreams];
	__shared__ float sh_raw[kGemma3nMaxStreams * kGemma3nMaxStreams];
	const uint32_t   t = blockIdx.x;
	if (t >= n)
		return;
	const uint32_t tid = threadIdx.x;
	if (tid < p)
		sh_mod[tid] = tanhf(router_logits[static_cast<uint64_t>(t) * p + tid]);
	__syncthreads();
	if (tid < p * p) {
		const float *wrow = predict_coef + static_cast<uint64_t>(tid) * p;
		float        acc  = 0.0f;
		for (uint32_t k = 0u; k < p; k++)
			acc += wrow[k] * sh_mod[k];
		sh_raw[tid] = acc;
	}
	__syncthreads();

	const uint64_t res_dim = static_cast<uint64_t>(p) * d;
	const float   *ht      = h + static_cast<uint64_t>(t) * res_dim;
	float         *pt      = pred + static_cast<uint64_t>(t) * res_dim;
	for (uint32_t i = tid; i < d; i += blockDim.x) {
		for (uint32_t c = 0u; c < p; c++) {
			float acc = ht[static_cast<uint64_t>(c) * d + i];
			for (uint32_t r = 0u; r < p; r++)
				acc += sh_raw[c * p + r] * ht[static_cast<uint64_t>(r) * d + i];
			pt[static_cast<uint64_t>(c) * d + i] = acc;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 4. AltUp correct                                                           */
/* -------------------------------------------------------------------------- */

/*
 * modalities = tanh(router_logits[row]); coefs[s] = 1 + sum_k correct_coef[s * p + k] * modalities[k];
 * out[s] = pred[s] + coefs[s] * (activated - pred[active_idx]). pred and out are [n][p * d], activated [n][d]; out may
 * not alias pred. Grid: (n, 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void altup_correct_mix_f32(const float *pred,
									const float *activated,
									const float *router_logits,
									const float *correct_coef,
									float       *out,
									uint32_t     n,
									uint32_t     d,
									uint32_t     p,
									uint32_t     active_idx)
{
	__shared__ float sh_mod[kGemma3nMaxStreams];
	__shared__ float sh_coef[kGemma3nMaxStreams];
	const uint32_t   t = blockIdx.x;
	if (t >= n)
		return;
	const uint32_t tid = threadIdx.x;
	if (tid < p)
		sh_mod[tid] = tanhf(router_logits[static_cast<uint64_t>(t) * p + tid]);
	__syncthreads();
	if (tid < p) {
		const float *wrow = correct_coef + static_cast<uint64_t>(tid) * p;
		float        acc  = 1.0f;
		for (uint32_t k = 0u; k < p; k++)
			acc += wrow[k] * sh_mod[k];
		sh_coef[tid] = acc;
	}
	__syncthreads();

	const uint64_t res_dim = static_cast<uint64_t>(p) * d;
	const float   *pt      = pred + static_cast<uint64_t>(t) * res_dim;
	const float   *act     = activated + static_cast<uint64_t>(t) * d;
	float         *ot      = out + static_cast<uint64_t>(t) * res_dim;
	for (uint32_t i = tid; i < d; i += blockDim.x) {
		const float delta = act[i] - pt[static_cast<uint64_t>(active_idx) * d + i];
		for (uint32_t s = 0u; s < p; s++)
			ot[static_cast<uint64_t>(s) * d + i] = pt[static_cast<uint64_t>(s) * d + i] + sh_coef[s] * delta;
	}
}

/* -------------------------------------------------------------------------- */
/* 5. PLE injection into streams 1 .. p - 1                                   */
/* -------------------------------------------------------------------------- */

/* hidden[t][s * d + i] += delta[t][i] for s = 1 .. p - 1 (stream 0 stays untouched). Grid: (n, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ __launch_bounds__(256) void altup_ple_add_inactive_f32(float       *hidden,
									     const float *delta,
									     uint32_t     n,
									     uint32_t     d,
									     uint32_t     p)
{
	const uint32_t t = blockIdx.x;
	if (t >= n)
		return;
	float       *ht = hidden + static_cast<uint64_t>(t) * p * d;
	const float *dt = delta + static_cast<uint64_t>(t) * d;
	for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
		const float v = dt[i];
		for (uint32_t s = 1u; s < p; s++)
			ht[static_cast<uint64_t>(s) * d + i] += v;
	}
}

/* -------------------------------------------------------------------------- */
/* 6. Laurel combine                                                          */
/* -------------------------------------------------------------------------- */

/*
 * With laurel_raw (= laurel_r(laurel_l(x_norm))):
 *   laurel_out = x_norm + rmsnorm(laurel_raw, post_w);  out = ((active_pred + attn_out) + laurel_out) / sqrt(2)
 * Without it (laurel_raw == nullptr): out = active_pred + attn_out. out may alias active_pred. Rows are [n][d].
 * Grid: (n, 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void laurel_combine_f32(const float *active_pred,
								     const float *attn_out,
								     const float *x_norm,
								     const float *laurel_raw,
								     const float *post_w,
								     float       *out,
								     uint32_t     n,
								     uint32_t     d,
								     float        eps)
{
	__shared__ float sh[32];
	const uint32_t   t = blockIdx.x;
	if (t >= n)
		return;
	const uint64_t row = static_cast<uint64_t>(t) * d;
	if (laurel_raw == nullptr) {
		for (uint32_t i = threadIdx.x; i < d; i += blockDim.x)
			out[row + i] = active_pred[row + i] + attn_out[row + i];
		return;
	}
	float ss = 0.0f;
	for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
		const float v = laurel_raw[row + i];
		ss            = fmaf(v, v, ss);
	}
	const float inv        = rsqrtf(gemma3n_block_sum(ss, sh) / static_cast<float>(d) + eps);
	const float inv_sqrt_2 = 0.70710678118654752f;
	for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
		const float laurel_out = x_norm[row + i] + laurel_raw[row + i] * inv * post_w[i];
		out[row + i]           = ((active_pred[row + i] + attn_out[row + i]) + laurel_out) * inv_sqrt_2;
	}
}

/* -------------------------------------------------------------------------- */
/* 7. Gaussian Top-K activation-sparse GeGLU                                  */
/* -------------------------------------------------------------------------- */

/*
 * Per token row of d_ff gate values: mean = mean(gate), std = sqrt(mean((gate - mean)^2)) (population, 1 / d_ff),
 * cutoff = mean + std * std_mul, g = max(gate - cutoff, 0), out = gelu_tanh(g) * up. Two passes over the row (mean, then
 * variance), then the element-wise pass. out may alias gate. Grid: (n, 1, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void gaussian_topk_geglu_tanh_f32(const float *gate,
									       const float *up,
									       float       *out,
									       uint32_t     n,
									       uint32_t     d_ff,
									       float        std_mul)
{
	__shared__ float sh[32];
	const uint32_t   t = blockIdx.x;
	if (t >= n)
		return;
	const uint64_t row   = static_cast<uint64_t>(t) * d_ff;
	const float    inv_n = 1.0f / static_cast<float>(d_ff);

	float sum = 0.0f;
	for (uint32_t j = threadIdx.x; j < d_ff; j += blockDim.x)
		sum += gate[row + j];
	const float mean = gemma3n_block_sum(sum, sh) * inv_n;

	float var = 0.0f;
	for (uint32_t j = threadIdx.x; j < d_ff; j += blockDim.x) {
		const float diff = gate[row + j] - mean;
		var              = fmaf(diff, diff, var);
	}
	const float cutoff = fmaf(sqrtf(gemma3n_block_sum(var, sh) * inv_n), std_mul, mean);

	for (uint32_t j = threadIdx.x; j < d_ff; j += blockDim.x) {
		const float g = fmaxf(gate[row + j] - cutoff, 0.0f);
		out[row + j]  = gemma3n_gelu_tanh(g) * up[row + j];
	}
}

#endif /* CINDER_GEMMA3N_OPS_HIP */
