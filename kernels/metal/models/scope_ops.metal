/*
 * Cinder: kernels/metal/models/scope_ops.metal
 *
 * Cinder Scope residual-stream activation steering kernel for Metal 3.1.
 */
#ifndef CINDER_ENGINE_METAL_SCOPE_OPS_METAL
#define CINDER_ENGINE_METAL_SCOPE_OPS_METAL

/* -------------------------------------------------------------------------- */
/* Cinder Scope residual-stream activation steering                           */
/*   Grid: (hc_mult, 1, 1) threadgroups of 256 threads per token row.         */
/*   steer_buf packs remove_basis[0..n_remove-1] then optional add_vec.       */
/* -------------------------------------------------------------------------- */

kernel void scope_steer_apply_row(device float              *hidden    [[buffer(0)]],
				  device const float        *steer_buf [[buffer(1)]],
				  constant ScopeSteerParams &p         [[buffer(2)]],
				  uint tgid                            [[threadgroup_position_in_grid]],
				  uint tid                             [[thread_index_in_threadgroup]],
				  uint tg_size                         [[threads_per_threadgroup]],
				  uint sg                              [[simdgroup_index_in_threadgroup]],
				  uint lane                            [[thread_index_in_simdgroup]],
				  uint n_sg                            [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.hc_mult || p.d_model == 0u)
		return;

	device float *row = hidden + (ulong(p.row_offset) * ulong(p.hc_mult) + ulong(tgid)) * ulong(p.d_model);
	threadgroup float tg_sum[32];

	for (uint k = 0u; k < p.n_remove; k++) {
		device const float *u = steer_buf + ulong(k) * ulong(p.d_model);
		float acc = 0.0f;
		for (uint i = tid; i < p.d_model; i += tg_size)
			acc = fma(row[i], u[i], acc);

		acc = simd_sum(acc);
		if (lane == 0u)
			tg_sum[sg] = acc;
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (sg == 0u) {
			float val = (lane < n_sg) ? tg_sum[lane] : 0.0f;
			val = simd_sum(val);
			if (lane == 0u)
				tg_sum[0] = val;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		const float proj = tg_sum[0];
		for (uint i = tid; i < p.d_model; i += tg_size)
			row[i] -= proj * u[i];
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	if (p.has_add != 0u) {
		device const float *add_vec = steer_buf + ulong(p.n_remove) * ulong(p.d_model);
		for (uint i = tid; i < p.d_model; i += tg_size)
			row[i] += add_vec[i];
	}
}

#endif /* CINDER_ENGINE_METAL_SCOPE_OPS_METAL */
