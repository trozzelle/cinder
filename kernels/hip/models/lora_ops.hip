/*
 * Cinder: engine/kernels/lora_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 runtime LoRA
 * residual projection kernels:
 *   y[t, out_offset + o] += eff_scale * sum_r (sum_k x[t, k] * A[r, k]) * B[o, r]
 *
 *   lora_project_a_f16      tmp[t, r] = dot(x[t, :], A[r, :])
 *   lora_project_b_add_f16  y[t, out_offset + o] += eff_scale * dot(tmp[t, :], B[o, :])
 *
 * Hardware invariants:
 *   - Atomic-free (zero system-scope PCIe atomics on host-mapped TB5 memory).
 *   - Wave32 shuffle reductions via wave32_sum (hip_common.hip); zero scratch bytes.
 */

#ifndef CINDER_LORA_OPS_HIP
#define CINDER_LORA_OPS_HIP

#include "hip/core/hip_common.hip"

/*
 * Stage 1: tmp[t, r] = sum_{k=0..in_dim-1} x[t, k] * f16_bits_to_f32(a_f16[r, k])
 *   x:     [n_tokens, in_dim] FP32
 *   a_f16: [rank, in_dim] IEEE-754 FP16
 *   tmp:   [n_tokens, rank] FP32
 * Grid: (ceil(rank / 8), n_tokens, 1), Block: (256, 1, 1) (8 Wave32 warps per block).
 */
extern "C" __global__ __launch_bounds__(256) void lora_project_a_f16(const float    *x,
								      const uint16_t *a_f16,
								      float          *tmp,
								      uint32_t        in_dim,
								      uint32_t        rank,
								      uint32_t        n_tokens)
{
	const uint32_t warp = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t r    = blockIdx.x * 8u + warp;
	const uint32_t t    = blockIdx.y;

	if (r >= rank || t >= n_tokens)
		return;

	const float    *xr = x + static_cast<uint64_t>(t) * static_cast<uint64_t>(in_dim);
	const uint16_t *ar = a_f16 + static_cast<uint64_t>(r) * static_cast<uint64_t>(in_dim);

	float acc = 0.0f;
	for (uint32_t k = lane; k < in_dim; k += 32u)
		acc = fmaf(xr[k], f16_bits_to_f32(ar[k]), acc);

	acc = wave32_sum(acc);
	if (lane == 0u)
		tmp[static_cast<uint64_t>(t) * static_cast<uint64_t>(rank) + r] = acc;
}

/*
 * Stage 2: y[t, out_offset + o] += eff_scale * sum_{r=0..rank-1} tmp[t, r] * f16_bits_to_f32(b_f16[o, r])
 *   tmp:   [n_tokens, rank] FP32
 *   b_f16: [out_dim, rank] IEEE-754 FP16
 *   y:     [n_tokens, out_stride] FP32
 * Grid: (ceil(out_dim / 256), n_tokens, 1), Block: (256, 1, 1).
 */
extern "C" __global__ __launch_bounds__(256) void lora_project_b_add_f16(const float    *tmp,
									  const uint16_t *b_f16,
									  float          *y,
									  uint32_t        rank,
									  uint32_t        out_dim,
									  uint32_t        out_stride,
									  uint32_t        out_offset,
									  uint32_t        n_tokens,
									  float           eff_scale)
{
	const uint32_t o = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t t = blockIdx.y;

	if (o >= out_dim || t >= n_tokens)
		return;

	const float    *tr = tmp + static_cast<uint64_t>(t) * static_cast<uint64_t>(rank);
	const uint16_t *br = b_f16 + static_cast<uint64_t>(o) * static_cast<uint64_t>(rank);

	float acc = 0.0f;
	for (uint32_t r = 0u; r < rank; r++)
		acc = fmaf(tr[r], f16_bits_to_f32(br[r]), acc);

	const uint64_t y_idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(out_stride) +
			       static_cast<uint64_t>(out_offset) + static_cast<uint64_t>(o);
	y[y_idx] = fmaf(eff_scale, acc, y[y_idx]);
}

#endif /* CINDER_LORA_OPS_HIP */
