/*
 * Cinder: kernels/hip/models/scope_ops.hip
 *
 * Cinder Scope activation steering and diagnostic WMMA lane-map probe kernels for HIP/CUDA.
 */
#ifndef CINDER_HIP_SCOPE_OPS_HIP
#define CINDER_HIP_SCOPE_OPS_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* Cinder Scope: scope_steer_apply_row                                        */
/*   Applies orthonormal projection removal (k < n_remove) and optional       */
/*   additive shift to every stream s in [0, hc_mult) of token `row_offset`.  */
/*   Grid: (hc_mult, 1, 1), Block: (256, 1, 1)                                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void scope_steer_apply_row(
	float       *hidden,
	const float *remove_basis,
	const float *add_vec,
	uint32_t     d_model,
	uint32_t     hc_mult,
	uint32_t     n_remove,
	uint32_t     has_add,
	uint32_t     row_offset)
{
	const uint32_t s       = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (s >= hc_mult || d_model == 0u)
		return;

	float *row = hidden +
		     (static_cast<uint64_t>(row_offset) * static_cast<uint64_t>(hc_mult) +
		      static_cast<uint64_t>(s)) *
			     static_cast<uint64_t>(d_model);

	__shared__ float sh_sum[32];

	for (uint32_t k = 0u; k < n_remove; k++) {
		const float *u = remove_basis + static_cast<uint64_t>(k) * static_cast<uint64_t>(d_model);
		float acc = 0.0f;
		for (uint32_t i = tid; i < d_model; i += tg_size)
			acc = fmaf(row[i], u[i], acc);
		acc = wave32_sum(acc);
		if (lane == 0u)
			sh_sum[warp] = acc;
		__syncthreads();

		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_sum[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_sum[0] = v;
		}
		__syncthreads();

		const float proj = sh_sum[0];
		for (uint32_t i = tid; i < d_model; i += tg_size)
			row[i] = fmaf(-proj, u[i], row[i]);
		__syncthreads();
	}

	if (has_add != 0u) {
		for (uint32_t i = tid; i < d_model; i += tg_size)
			row[i] += add_vec[i];
	}
}

/*
 * Diagnostic single-warp 16x16x16 Tensor Core / WMMA lane-map probe:
 * computes C[16x16] = A[16x16] * B[16x16]^T (A, B, C row-major FP32).
 * Launch: grid (1, 1, 1), block (32, 1, 1).
 */
extern "C" __global__ __launch_bounds__(32) void wmma_lane_probe_f16(const float *A,
								     const float *B,
								     float       *C)
{
	__shared__ gpu_f16 sh_A[16u * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ gpu_f16 sh_B[16u * WMMA_LDS] __attribute__((aligned(16)));

	const uint32_t lane = threadIdx.x & 31u;
	for (uint32_t idx = lane; idx < 16u * 16u; idx += 32u) {
		const uint32_t r = idx >> 4;
		const uint32_t k = idx & 15u;
		sh_A[r * WMMA_LDS + k] = gpu_f16_from_f32(A[idx]);
		sh_B[r * WMMA_LDS + k] = gpu_f16_from_f32(B[idx]);
	}
	__syncthreads();

	const f16x8 a = wmma_load_a_16x16<f16x8>(sh_A, WMMA_LDS, 0u, 0u, lane);
	const f16x8 b = wmma_load_b_16x16<f16x8>(sh_B, WMMA_LDS, 0u, 0u, lane);
	f32x8       c = wmma_zero_acc();
	c             = wmma_step(a, b, c);
	wmma_store_c_16x16(C, 16u, 0u, 0u, 16u, 16u, nullptr, c, lane);
}

#endif /* CINDER_HIP_SCOPE_OPS_HIP */
