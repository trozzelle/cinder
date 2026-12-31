/*
 * Cinder: kernels/hip/models/moe_ops.hip
 *
 * MoE top-K router and gated shared-expert kernels for HIP/CUDA.
 */
#ifndef CINDER_HIP_MOE_OPS_HIP
#define CINDER_HIP_MOE_OPS_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 10. MoE Kernels (qwen35moe & qwen4exp + heterogeneous expert-split)        */
/* -------------------------------------------------------------------------- */

/*
 * moe_router_topk:
 *   Grid: (n_tokens, 1, 1), Block: (128, 1, 1) (4 wave32 warps)
 *   Dynamic shared memory: n_experts * sizeof(float)
 */
extern "C" __global__ __launch_bounds__(128) void moe_router_topk(const float *logits,
					   int32_t     *expert_ids,
					   float       *expert_weights,
					   uint32_t     n_tokens,
					   uint32_t     n_experts,
					   uint32_t     top_k,
					   uint32_t     norm_weights,
					   float        weights_scale,
					   uint32_t     softmax_after_topk,
					   uint32_t     sigmoid,
					   const float *per_expert_scale)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (t >= n_tokens)
		return;

	extern __shared__ float sh_probs[];
	__shared__ float sh_red[32];
	__shared__ float sh_red2[32];

	const float *row = logits + static_cast<uint64_t>(t) * static_cast<uint64_t>(n_experts);

	if (sigmoid != 0u || softmax_after_topk != 0u) {
		for (uint32_t e = tid; e < n_experts; e += tg_size)
			sh_probs[e] = row[e];
		__syncthreads();
	} else {
		/* 1. Parallel max */
		float lmax = -INFINITY;
		for (uint32_t e = tid; e < n_experts; e += tg_size)
			lmax = fmaxf(lmax, row[e]);
		lmax = wave32_max(lmax);
		if (lane == 0u)
			sh_red[warp] = lmax;
		__syncthreads();

		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : -INFINITY;
			v = wave32_max(v);
			if (lane == 0u)
				sh_red[0] = v;
		}
		__syncthreads();
		const float max_v = sh_red[0];

		/* 2. Parallel exp + sum */
		float lsum = 0.0f;
		for (uint32_t e = tid; e < n_experts; e += tg_size) {
			const float ev = expf(row[e] - max_v);
			sh_probs[e] = ev;
			lsum += ev;
		}
		lsum = wave32_sum(lsum);
		if (lane == 0u)
			sh_red2[warp] = lsum;
		__syncthreads();

		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red2[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_red2[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
		}
		__syncthreads();
		const float inv_sum = sh_red2[0];

		for (uint32_t e = tid; e < n_experts; e += tg_size)
			sh_probs[e] *= inv_sum;
		__syncthreads();
	}

	/* 3. Deterministic top-K selection (tie-break: smaller expert index) */
	if (warp == 0u) {
		const uint64_t out_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k);
		float w_sum = 0.0f;

		for (uint32_t k = 0u; k < top_k; k++) {
			float    best_v = -INFINITY;
			uint32_t best_e = 0xFFFFFFFFu;
			for (uint32_t e = lane; e < n_experts; e += 32u) {
				const float pv = sh_probs[e];
				if (isnan(pv))
					continue;
				if (best_e == 0xFFFFFFFFu || pv > best_v ||
				    (pv == best_v && e < best_e)) {
					best_v = pv;
					best_e = e;
				}
			}
			for (uint32_t delta = 16u; delta > 0u; delta >>= 1) {
				const float    ov = gpu_shfl_down(best_v, static_cast<int>(delta));
				const uint32_t oe = gpu_shfl_down(best_e, static_cast<int>(delta));
				if (oe != 0xFFFFFFFFu &&
				    (best_e == 0xFFFFFFFFu || ov > best_v ||
				     (ov == best_v && oe < best_e))) {
					best_v = ov;
					best_e = oe;
				}
			}
			if (lane == 0u) {
				if (best_e < n_experts) {
					sh_probs[best_e] = NAN;
					expert_ids[out_base + k] = static_cast<int32_t>(best_e);
					expert_weights[out_base + k] = best_v;
					w_sum += best_v;
				} else {
					expert_ids[out_base + k] = 0;
					expert_weights[out_base + k] =
						(sigmoid != 0u || softmax_after_topk != 0u) ? -INFINITY : 0.0f;
				}
			}
			__threadfence_block();
		}

		if (lane == 0u) {
			if (sigmoid != 0u) {
				float top_sum = 0.0f;
				for (uint32_t k = 0u; k < top_k; k++) {
					const float sv = sigmoid_f32(expert_weights[out_base + k]);
					expert_weights[out_base + k] = sv;
					top_sum += sv;
				}
				const float scale = (norm_weights != 0u && top_sum > 0.0f)
						    ? (weights_scale / top_sum)
						    : weights_scale;
				for (uint32_t k = 0u; k < top_k; k++)
					expert_weights[out_base + k] *= scale;
			} else if (softmax_after_topk != 0u) {
				float max_k = -INFINITY;
				for (uint32_t k = 0u; k < top_k; k++) {
					if (expert_weights[out_base + k] > max_k)
						max_k = expert_weights[out_base + k];
				}
				float sum_k = 0.0f;
				if (max_k > -INFINITY) {
					for (uint32_t k = 0u; k < top_k; k++) {
						const float ev = expf(expert_weights[out_base + k] - max_k);
						expert_weights[out_base + k] = ev;
						sum_k += ev;
					}
				} else {
					for (uint32_t k = 0u; k < top_k; k++)
						expert_weights[out_base + k] = 0.0f;
				}
				const float scale = (sum_k > 0.0f) ? (weights_scale / sum_k) : 0.0f;
				for (uint32_t k = 0u; k < top_k; k++)
					expert_weights[out_base + k] *= scale;
			} else {
				const float scale = (norm_weights != 0u && w_sum > 0.0f)
						    ? (weights_scale / w_sum)
						    : weights_scale;
				for (uint32_t k = 0u; k < top_k; k++)
					expert_weights[out_base + k] *= scale;
			}
			if (per_expert_scale != nullptr) {
				for (uint32_t k = 0u; k < top_k; k++) {
					const int32_t eid = expert_ids[out_base + k];
					if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts)
						expert_weights[out_base + k] *= per_expert_scale[eid];
				}
			}
		}
	}
}

/*
 * shared_expert_gate_add:
 *   Grid: (n_tokens, 1, 1), Block: (256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void shared_expert_gate_add(const float *x_norm,
						  const float *gate_w,
						  const float *shexp_out,
						  float       *moe_out,
						  uint32_t     n_tokens,
						  uint32_t     d_model,
						  uint32_t     has_gate)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (t >= n_tokens)
		return;

	__shared__ float sh_red[32];
	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	float g = 1.0f;

	if (has_gate != 0u) {
		float d_acc = 0.0f;
		for (uint32_t i = tid; i < d_model; i += tg_size)
			d_acc = fmaf(x_norm[base + i], gate_w[i], d_acc);
		d_acc = wave32_sum(d_acc);
		if (lane == 0u)
			sh_red[warp] = d_acc;
		__syncthreads();

		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_red[0] = sigmoid_f32(v);
		}
		__syncthreads();
		g = sh_red[0];
	}

	for (uint32_t i = tid; i < d_model; i += tg_size)
		moe_out[base + i] = fmaf(g, shexp_out[base + i], moe_out[base + i]);
}

extern "C" __global__ __launch_bounds__(256) void shared_expert_gate_add_residual(const float *x_norm,
										  const float *gate_w,
										  const float *shexp_out,
										  const float *moe_out,
										  float       *hidden,
										  uint32_t     n_tokens,
										  uint32_t     d_model,
										  uint32_t     has_gate)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (t >= n_tokens)
		return;

	__shared__ float sh_red[32];
	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	float g = 1.0f;

	if (has_gate != 0u) {
		float d_acc = 0.0f;
		for (uint32_t i = tid; i < d_model; i += tg_size)
			d_acc = fmaf(x_norm[base + i], gate_w[i], d_acc);
		d_acc = wave32_sum(d_acc);
		if (lane == 0u)
			sh_red[warp] = d_acc;
		__syncthreads();

		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_red[0] = sigmoid_f32(v);
		}
		__syncthreads();
		g = sh_red[0];
	}

	for (uint32_t i = tid; i < d_model; i += tg_size)
		hidden[base + i] += fmaf(g, shexp_out[base + i], moe_out[base + i]);
}

extern "C" __global__ __launch_bounds__(256) void shared_expert_gate_add_residual_rmsnorm(float       *x_norm,
											  const float *gate_w,
											  const float *shexp_out,
											  const float *moe_out,
											  float       *hidden,
											  const float *next_norm_w,
											  uint32_t     n_tokens,
											  uint32_t     d_model,
											  uint32_t     has_gate,
											  float        eps)
{
	const uint32_t t       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (t >= n_tokens)
		return;

	__shared__ float sh_red[32];
	const uint64_t base = static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	float g = 1.0f;

	if (has_gate != 0u) {
		float d_acc = 0.0f;
		for (uint32_t i = tid; i < d_model; i += tg_size)
			d_acc = fmaf(x_norm[base + i], gate_w[i], d_acc);
		d_acc = wave32_sum(d_acc);
		if (lane == 0u)
			sh_red[warp] = d_acc;
		__syncthreads();

		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_red[0] = sigmoid_f32(v);
		}
		__syncthreads();
		g = sh_red[0];
	}

	float ss = 0.0f;
	for (uint32_t i = tid; i < d_model; i += tg_size) {
		const float h = hidden[base + i] + fmaf(g, shexp_out[base + i], moe_out[base + i]);
		hidden[base + i] = h;
		ss = fmaf(h, h, ss);
	}
	ss = wave32_sum(ss);
	if (lane == 0u)
		sh_red[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_red[lane] : 0.0f;
		val = wave32_sum(val);
		if (lane == 0u)
			sh_red[0] = rsqrtf(val / static_cast<float>(d_model) + eps);
	}
	__syncthreads();

	const float inv = sh_red[0];
	for (uint32_t i = tid; i < d_model; i += tg_size)
		x_norm[base + i] = hidden[base + i] * inv * next_norm_w[i];
}

#endif /* CINDER_HIP_MOE_OPS_HIP */
