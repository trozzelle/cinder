/*
 * Cinder: kernels/metal/quant/quant_fitq_gemv.metal
 *
 * Dense FITQ Metal 3.1 decode GEMV and simdgroup_matrix MMA prefill kernels.
 */
#ifndef CINDER_ENGINE_QUANT_FITQ_GEMV_METAL
#define CINDER_ENGINE_QUANT_FITQ_GEMV_METAL

kernel void matmul_fitq_gemv(device const float           *X_rot     [[buffer(0)]],
			     device const uchar           *W         [[buffer(1)]],
			     device const half            *s_row     [[buffer(2)]],
			     device const float           *bias      [[buffer(3)]],
			     device float                 *Y         [[buffer(4)]],
			     constant MetalFitqMatmulParams &p       [[buffer(5)]],
			     uint2 tgid                              [[threadgroup_position_in_grid]],
			     uint  sg                                [[simdgroup_index_in_threadgroup]],
			     uint  lane                              [[thread_index_in_simdgroup]],
			     uint2 tpg                               [[threads_per_threadgroup]])
{
	const uint tok = tgid.y;
	if (tok >= p.n_tokens)
		return;
	device const float *xrow = X_rot + ulong(tok) * ulong(p.K);
	device float       *yrow = Y + ulong(tok) * ulong(p.R);
	const uint add_bias_now  = (p.rot_out <= 1u) ? p.has_bias : 0u;

	threadgroup float sh_acc[64];
	if ((p.kind == FITQ_KIND_PACKED || p.kind == FITQ_KIND_PLAIN8) && p.x_aligned16 != 0u) {
		const uint row0 = tgid.x * 16u;
		if (row0 >= p.R)
			return;
		fitq_dot_16rows_tg(W, s_row, xrow, yrow, bias, add_bias_now,
				   row0, row0, p.K, p.w_row_bytes,
				   p.kind, p.code, p.unit_f32, sg, tpg.x >> 5, lane, sh_acc);
		return;
	}

	const uint r = tgid.x * 4u + sg;
	if (r >= p.R)
		return;
	float v = fitq_dot_row_sg(W, s_row, xrow, r, p.K, p.w_row_bytes,
				  p.kind, p.code, p.unit_f32, p.w_words, lane);
	if (lane == 0u) {
		if (add_bias_now != 0u)
			v += bias[r];
		yrow[r] = v;
	}
}

/* -------------------------------------------------------------------------- */
/* 5. Metal 3.1 simdgroup_matrix prefill GEMM (reuses metal_mma.metal)        */
/*    Grid: (ceil(R / 64), ceil(n_tokens / 32), 1), Threads: (128, 1, 1)      */
/* -------------------------------------------------------------------------- */

kernel void matmul_fitq_mma(device const float           *X_rot [[buffer(0)]],
			    device const uchar           *W     [[buffer(1)]],
			    device const half            *s_row [[buffer(2)]],
			    device const float           *bias  [[buffer(3)]],
			    device float                 *Y     [[buffer(4)]],
			    constant MetalFitqMatmulParams &p   [[buffer(5)]],
			    uint2 tgid                          [[threadgroup_position_in_grid]],
			    uint  tid                           [[thread_index_in_threadgroup]],
			    uint  sg                            [[simdgroup_index_in_threadgroup]])
{
	alignas(8) threadgroup float sh_C[MMA_SMEM_FLOATS];
	const uint n0 = tgid.x * MMA_BN;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;

	threadgroup half *sh_A = (threadgroup half *)sh_C;
	threadgroup half *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, X_rot, m0, k0, p.n_tokens, p.K, tid);
		fitq_load_b_tile<MMA_LD>(sh_B, W, s_row, n0, n_valid, k0, p.K,
					 p.w_row_bytes, p.kind, p.code, p.unit_f32, p.w_words, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	/* When rot_out > 1, bias is deferred to fitq_rotate_out epilogue. */
	const uint add_bias_now = (p.rot_out <= 1u) ? p.has_bias : 0u;
	metal_mma_epilogue_store(sh_C, Y, bias, add_bias_now, acc, m0, n0, p.n_tokens, p.R,
				 sg_m, sg_n, tid);
}


#endif /* CINDER_ENGINE_QUANT_FITQ_GEMV_METAL */
