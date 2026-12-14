/*
 * Cinder: engine/kernels/lora_ops.metal
 *
 * Runtime FP16-weight / FP32-activation LoRA residual kernels:
 *   - lora_project_a_f16:     tmp[t, r] = sum_k x[t, k] * float(A[r, k])
 *   - lora_project_b_add_f16: y[t, out_offset + o] += eff_scale * sum_r tmp[t, r] * float(B[o, r])
 */
#ifndef CINDER_ENGINE_LORA_OPS_METAL
#define CINDER_ENGINE_LORA_OPS_METAL

constant uint LORA_TILE_T = 4u;

struct LoraProjectAParams {
	cinder_u64 x_byte_offset;
	cinder_u32 in_dim;
	cinder_u32 rank;
	cinder_u32 n_tokens;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct LoraProjectBParams {
	cinder_u64 y_byte_offset;
	cinder_u32 out_stride;
	cinder_u32 out_offset;
	cinder_u32 out_dim;
	cinder_u32 rank;
	cinder_u32 n_tokens;
	float      eff_scale;
};

/*
 * Project activations x [n_tokens, in_dim] (FP32) through A [rank, in_dim] (FP16)
 * into tmp [n_tokens, rank] (FP32).
 * Grid: ((rank + 3) / 4, (n_tokens + 3) / 4, 1), threadsPerThreadgroup: (128, 1, 1).
 */
kernel void lora_project_a_f16(device const uchar          *x_raw [[buffer(0)]],
			       device const half           *A     [[buffer(1)]],
			       device float                *tmp   [[buffer(2)]],
			       constant LoraProjectAParams &p     [[buffer(3)]],
			       uint2 tgid                         [[threadgroup_position_in_grid]],
			       uint  sg                           [[simdgroup_index_in_threadgroup]],
			       uint  lane                         [[thread_index_in_simdgroup]],
			       uint  n_sg                         [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * LORA_TILE_T;
	if (r >= p.rank || t0 >= p.n_tokens)
		return;

	const uint nt = min(LORA_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.in_dim);
	device const float *X = (device const float *)(x_raw + p.x_byte_offset);
	device const half *ar = A + ulong(r) * K;

	if (nt == 1u) {
		device const float *x0 = X + ulong(t0) * K;
		float acc = 0.0f;
		for (uint k = lane; k < p.in_dim; k += 32u)
			acc = fma(x0[k], float(ar[k]), acc);
		acc = simd_sum(acc);
		if (lane == 0u)
			tmp[ulong(t0) * ulong(p.rank) + ulong(r)] = acc;
		return;
	}

	device const float *x0 = X + ulong(t0) * K;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint k = lane; k < p.in_dim; k += 32u) {
		const float av = float(ar[k]);
		s0 = fma(x0[k], av, s0);
		s1 = fma(x1[k], av, s1);
		s2 = fma(x2[k], av, s2);
		s3 = fma(x3[k], av, s3);
	}
	s0 = simd_sum(s0);
	s1 = simd_sum(s1);
	s2 = simd_sum(s2);
	s3 = simd_sum(s3);

	if (lane == 0u) {
		const ulong R = ulong(p.rank);
		tmp[ulong(t0) * R + ulong(r)] = s0;
		if (nt > 1u)
			tmp[ulong(t0 + 1u) * R + ulong(r)] = s1;
		if (nt > 2u)
			tmp[ulong(t0 + 2u) * R + ulong(r)] = s2;
		if (nt > 3u)
			tmp[ulong(t0 + 3u) * R + ulong(r)] = s3;
	}
}

/*
 * Accumulate scaled B projection into y[t, out_offset + o]:
 *   y[t, out_offset + o] += eff_scale * sum_r tmp[t, r] * float(B[o, r])
 * Grid: ((out_dim + 3) / 4, (n_tokens + 3) / 4, 1), threadsPerThreadgroup: (128, 1, 1).
 */
kernel void lora_project_b_add_f16(device const float          *tmp   [[buffer(0)]],
				   device const half           *B     [[buffer(1)]],
				   device uchar                *y_raw [[buffer(2)]],
				   constant LoraProjectBParams &p     [[buffer(3)]],
				   uint2 tgid                         [[threadgroup_position_in_grid]],
				   uint  sg                           [[simdgroup_index_in_threadgroup]],
				   uint  lane                         [[thread_index_in_simdgroup]],
				   uint  n_sg                         [[simdgroups_per_threadgroup]])
{
	const uint o  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * LORA_TILE_T;
	if (o >= p.out_dim || t0 >= p.n_tokens)
		return;
	if (ulong(p.out_offset) + ulong(o) >= ulong(p.out_stride))
		return;

	const uint nt = min(LORA_TILE_T, p.n_tokens - t0);
	const ulong R = ulong(p.rank);
	device const half *br = B + ulong(o) * R;
	device float *Y = (device float *)(y_raw + p.y_byte_offset);
	const ulong stride = ulong(p.out_stride);
	const ulong col    = ulong(p.out_offset) + ulong(o);

	if (nt == 1u) {
		device const float *tp0 = tmp + ulong(t0) * R;
		float acc = 0.0f;
		for (uint r = lane; r < p.rank; r += 32u)
			acc = fma(tp0[r], float(br[r]), acc);
		acc = simd_sum(acc);
		if (lane == 0u) {
			const ulong dst = ulong(t0) * stride + col;
			Y[dst] = fma(p.eff_scale, acc, Y[dst]);
		}
		return;
	}

	device const float *tp0 = tmp + ulong(t0) * R;
	device const float *tp1 = tmp + ulong(t0 + (nt > 1u ? 1u : 0u)) * R;
	device const float *tp2 = tmp + ulong(t0 + (nt > 2u ? 2u : 0u)) * R;
	device const float *tp3 = tmp + ulong(t0 + (nt > 3u ? 3u : 0u)) * R;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint r = lane; r < p.rank; r += 32u) {
		const float bv = float(br[r]);
		s0 = fma(tp0[r], bv, s0);
		s1 = fma(tp1[r], bv, s1);
		s2 = fma(tp2[r], bv, s2);
		s3 = fma(tp3[r], bv, s3);
	}
	s0 = simd_sum(s0);
	s1 = simd_sum(s1);
	s2 = simd_sum(s2);
	s3 = simd_sum(s3);

	if (lane == 0u) {
		const ulong dst0 = ulong(t0) * stride + col;
		Y[dst0] = fma(p.eff_scale, s0, Y[dst0]);
		if (nt > 1u) {
			const ulong dst1 = ulong(t0 + 1u) * stride + col;
			Y[dst1] = fma(p.eff_scale, s1, Y[dst1]);
		}
		if (nt > 2u) {
			const ulong dst2 = ulong(t0 + 2u) * stride + col;
			Y[dst2] = fma(p.eff_scale, s2, Y[dst2]);
		}
		if (nt > 3u) {
			const ulong dst3 = ulong(t0 + 3u) * stride + col;
			Y[dst3] = fma(p.eff_scale, s3, Y[dst3]);
		}
	}
}

#endif /* CINDER_ENGINE_LORA_OPS_METAL */
