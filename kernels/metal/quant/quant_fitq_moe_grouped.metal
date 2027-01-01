/*
 * Cinder: kernels/metal/quant/quant_fitq_moe_grouped.metal
 *
 * Token-grouped FITQ Metal 3.1 32x64 MMA MoE prefill and rotation kernels.
 */
#ifndef CINDER_ENGINE_QUANT_FITQ_MOE_GROUPED_METAL
#define CINDER_ENGINE_QUANT_FITQ_MOE_GROUPED_METAL

/* 9. Token-grouped MoE prefill (uniform & mixed-code experts, indirect grid) */
/*    - fitq_rotate_in_grouped:               rotates sorted rows per tile    */
/*    - moe_grouped_gate_up_fitq_mma:         Metal 3.1 32x64 raw gate & up   */
/*    - moe_grouped_gate_up_swiglu_epilogue_fitq: in-place rot_out + SwiGLU   */
/*    - moe_grouped_down_fitq_mma:            Metal 3.1 32x64 raw down        */
/*    - fitq_rotate_out_grouped:              in-place rot_out for down       */
/* -------------------------------------------------------------------------- */

kernel void fitq_rotate_in_grouped(device const float              *sorted_x [[buffer(0)]],
				   device const uchar              *W_exp    [[buffer(1)]],
				   device const uint               *sign_in  [[buffer(2)]],
				   device const MetalMoeTileDesc   *tile_map [[buffer(3)]],
				   device float                    *X_rot    [[buffer(4)]],
				   constant MetalFitqMoeRotateParams &p      [[buffer(5)]],
				   threadgroup float                 *sh     [[threadgroup(0)]],
				   uint2 tgid                                [[threadgroup_position_in_grid]],
				   uint2 ntg                                 [[threadgroups_per_grid]],
				   uint  tid                                 [[thread_index_in_threadgroup]],
				   uint2 tg_dim                              [[threads_per_threadgroup]])
{
	const uint tg_size = tg_dim.x;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u || tgid.x >= td.m_len)
		return;

	uint flags = p.base_flags;
	if (p.is_mixed != 0u) {
		device const FitqDeviceExpertMeta *em =
			(device const FitqDeviceExpertMeta *)(W_exp + ulong(td.local_exp) * p.w_exp_stride);
		flags = em->flags;
	}
	const uint rot_in = 1u << ((flags >> 6) & 0xFu);
	device const uint *si = (device const uint *)((device const uchar *)sign_in +
						      ulong(td.local_exp) * p.si_exp_stride);

	const uint n_waves = tg_size >> 5;
	const uint sg      = tid >> 5;
	const uint lane    = tid & 31u;
	for (uint row = tgid.x; row < td.m_len; row += ntg.x) {
		const uint m = td.m_start + row;
		device const float *xrow = sorted_x + ulong(m) * ulong(p.K);
		device float       *orow = X_rot + ulong(p.out_elem_offset) + ulong(m) * ulong(p.K);
		if (rot_in <= 1u) {
			for (uint i = tid; i < p.K; i += tg_size)
				orow[i] = xrow[i];
			continue;
		}
		if (rot_in <= 128u) {
			const uint n_chunks = (p.K + 127u) >> 7;
			for (uint c = sg; c < n_chunks; c += n_waves)
				fitq_simd_rot_in_128(xrow, si, orow, c << 7, p.K, rot_in, 1u, lane);
			continue;
		}
		for (uint b0 = 0u; b0 < p.K; b0 += rot_in) {
			fitq_tg_fwht_large_store(sh, xrow, si, orow, b0, rot_in, 1u, tid, tg_size);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	}
}

kernel void moe_grouped_gate_up_fitq_mma(device const float            *X_rot    [[buffer(0)]],
					 device const uchar            *gate_w   [[buffer(1)]],
					 device const half             *gate_s   [[buffer(2)]],
					 device const uchar            *up_w     [[buffer(3)]],
					 device const half             *up_s     [[buffer(4)]],
					 device const MetalMoeTileDesc *tile_map [[buffer(5)]],
					 device float                  *raw_gate [[buffer(6)]],
					 device float                  *raw_up   [[buffer(7)]],
					 constant MetalFitqMoeParams   &p        [[buffer(8)]],
					 uint2 tgid                              [[threadgroup_position_in_grid]],
					 uint  tid                               [[thread_index_in_threadgroup]],
					 uint  sg                                [[simdgroup_index_in_threadgroup]])
{
	alignas(8) threadgroup float sh_C[MMA_SMEM_GATE_UP_FLOATS];
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u)
		return;

	const FitqExpertSlice g = fitq_resolve_expert(gate_w, p.g_w_stride, td.local_exp, p.g_flags,
						      p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K);
	device const half *gs = (device const half *)((device const uchar *)gate_s +
						      ulong(td.local_exp) * p.g_s_stride);
	const FitqExpertSlice u = (p.fused_gate_up != 0u)
		? g
		: fitq_resolve_expert(up_w, p.u_w_stride, td.local_exp, p.u_flags,
				      p.u_w_row_bytes, p.u_w_words, p.u_unit_f32, p.K);
	device const half *us = (p.fused_gate_up != 0u)
		? gs
		: (device const half *)((device const uchar *)up_s +
					ulong(td.local_exp) * p.u_s_stride);

	threadgroup half *sh_A  = (threadgroup half *)sh_C;
	threadgroup half *sh_Bg = sh_A + MMA_BM * MMA_LD;
	threadgroup half *sh_Bu = sh_Bg + MMA_BN * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	const uint ur0     = (p.fused_gate_up != 0u) ? (p.R + n0) : n0;
	device const float *Xg = X_rot + ulong(td.m_start) * ulong(p.K);
	device const float *Xu = X_rot + ulong(p.up_x_elem_offset) + ulong(td.m_start) * ulong(p.K);

	simdgroup_float8x8 acc_g[2][4];
	simdgroup_float8x8 acc_u[2][4];
	metal_mma_zero_acc(acc_g);
	metal_mma_zero_acc(acc_u);

	if (p.up_x_elem_offset == 0u) {
		for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
			metal_mma_load_a_tile<half>(sh_A, Xg, 0u, k0, td.m_len, p.K, tid);
			fitq_load_b_tile<MMA_LD>(sh_Bg, g.w, gs, n0, n_valid, k0, p.K,
						 g.row_bytes, g.kind, g.code, g.unit_f32, g.w_words, tid);
			fitq_load_b_tile<MMA_LD>(sh_Bu, u.w, us, ur0, n_valid, k0, p.K,
						 u.row_bytes, u.kind, u.code, u.unit_f32, u.w_words, tid);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_kstep2<half>(sh_A, sh_Bg, sh_Bu, acc_g, acc_u, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	} else {
		for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
			metal_mma_load_a_tile<half>(sh_A, Xg, 0u, k0, td.m_len, p.K, tid);
			fitq_load_b_tile<MMA_LD>(sh_Bg, g.w, gs, n0, n_valid, k0, p.K,
						 g.row_bytes, g.kind, g.code, g.unit_f32, g.w_words, tid);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_kstep<half>(sh_A, sh_Bg, acc_g, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_load_a_tile<half>(sh_A, Xu, 0u, k0, td.m_len, p.K, tid);
			fitq_load_b_tile<MMA_LD>(sh_Bu, u.w, us, ur0, n_valid, k0, p.K,
						 u.row_bytes, u.kind, u.code, u.unit_f32, u.w_words, tid);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_kstep<half>(sh_A, sh_Bu, acc_u, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	}

	device float *dst_g = raw_gate + ulong(td.m_start) * ulong(p.R);
	const bool fuse_swiglu = (p.up_x_elem_offset == 0u) &&
				 ((p.g_flags & FITQ_FLAG_MIXED_EXP) == 0u) &&
				 ((p.u_flags & FITQ_FLAG_MIXED_EXP) == 0u) &&
				 (g.rot_out <= 1u) && (u.rot_out <= 1u);
	if (fuse_swiglu) {
		metal_mma_epilogue_swiglu_store(sh_C, dst_g, acc_g, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
		return;
	}
	device float *dst_u = raw_up + ulong(td.m_start) * ulong(p.R);
	metal_mma_epilogue_store(sh_C, dst_g, dst_g, 0u, acc_g, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	metal_mma_epilogue_store(sh_C, dst_u, dst_u, 0u, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

kernel void moe_grouped_gate_up_swiglu_epilogue_fitq(device float                  *sorted_act [[buffer(0)]],
						     device const float            *raw_up     [[buffer(1)]],
						     device const uchar            *gate_w     [[buffer(2)]],
						     device const uint             *gate_so    [[buffer(3)]],
						     device const uchar            *up_w       [[buffer(4)]],
						     device const uint             *up_so      [[buffer(5)]],
						     device const MetalMoeTileDesc *tile_map   [[buffer(6)]],
						     constant MetalFitqMoeParams   &p          [[buffer(7)]],
						     uint2 tgid                                [[threadgroup_position_in_grid]],
						     uint  tid                                 [[thread_index_in_threadgroup]])
{
	if ((tgid.x & 1u) != 0u)
		return;
	const uint b0 = tgid.x * 64u;
	if (b0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u)
		return;

	const uint gro = fitq_expert_rot_out(gate_w, p.g_w_stride, td.local_exp, p.g_flags);
	device const uint *gso = (device const uint *)((device const uchar *)gate_so +
						       ulong(td.local_exp) * p.g_so_stride);
	const uint uro = (p.fused_gate_up != 0u) ? gro
						 : fitq_expert_rot_out(up_w, p.u_w_stride, td.local_exp, p.u_flags);
	device const uint *uso = (p.fused_gate_up != 0u)
		? gso
		: (device const uint *)((device const uchar *)up_so +
					ulong(td.local_exp) * p.u_so_stride);

	const uint u_sign_base  = (p.fused_gate_up != 0u) ? (p.R + b0) : b0;
	const uint u_total_rows = (p.fused_gate_up != 0u) ? (2u * p.R) : p.R;
	const uint sg           = tid >> 5;
	const uint lane         = tid & 31u;

	for (uint row = sg; row < td.m_len; row += 4u) {
		const ulong row_off = ulong(td.m_start + row) * ulong(p.R);
		float vg[4], vu[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			vg[i] = (r < p.R) ? sorted_act[row_off + ulong(r)] : 0.0f;
			vu[i] = (r < p.R) ? raw_up[row_off + ulong(r)] : 0.0f;
		}
		fitq_simd_rot_out_128(vg, gso, b0, p.R, gro, lane);
		fitq_simd_rot_out_128(vu, uso, u_sign_base, u_total_rows, uro, lane);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			if (r < p.R)
				sorted_act[row_off + ulong(r)] = silu_f32(vg[i]) * vu[i];
		}
	}
}

kernel void moe_grouped_down_fitq_mma(device const float            *act_rot    [[buffer(0)]],
				      device const uchar            *down_w     [[buffer(1)]],
				      device const half             *down_s     [[buffer(2)]],
				      device const MetalMoeTileDesc *tile_map   [[buffer(3)]],
				      device float                  *sorted_out [[buffer(4)]],
				      constant MetalFitqMoeParams   &p          [[buffer(5)]],
				      uint2 tgid                                [[threadgroup_position_in_grid]],
				      uint  tid                                 [[thread_index_in_threadgroup]],
				      uint  sg                                  [[simdgroup_index_in_threadgroup]])
{
	alignas(8) threadgroup float sh_C[MMA_SMEM_FLOATS];
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u)
		return;

	const FitqExpertSlice d = fitq_resolve_expert(down_w, p.g_w_stride, td.local_exp, p.g_flags,
						      p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K);
	device const half *ds = (device const half *)((device const uchar *)down_s +
						      ulong(td.local_exp) * p.g_s_stride);

	threadgroup half *sh_A = (threadgroup half *)sh_C;
	threadgroup half *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *Xa = act_rot + ulong(td.m_start) * ulong(p.K);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, Xa, 0u, k0, td.m_len, p.K, tid);
		fitq_load_b_tile<MMA_LD>(sh_B, d.w, ds, n0, n_valid, k0, p.K,
					 d.row_bytes, d.kind, d.code, d.unit_f32, d.w_words, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	device float *dst = sorted_out + ulong(td.m_start) * ulong(p.R);
	metal_mma_epilogue_store(sh_C, dst, dst, 0u, acc, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

kernel void fitq_rotate_out_grouped(device float                  *sorted_out [[buffer(0)]],
				    device const uchar            *down_w     [[buffer(1)]],
				    device const uint             *down_so    [[buffer(2)]],
				    device const MetalMoeTileDesc *tile_map   [[buffer(3)]],
				    constant MetalFitqMoeParams   &p          [[buffer(4)]],
				    uint2 tgid                                [[threadgroup_position_in_grid]],
				    uint  tid                                 [[thread_index_in_threadgroup]])
{
	if ((tgid.x & 1u) != 0u)
		return;
	const uint b0 = tgid.x * 64u;
	if (b0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u)
		return;

	const uint dro = fitq_expert_rot_out(down_w, p.g_w_stride, td.local_exp, p.g_flags);
	if (dro <= 1u)
		return;
	device const uint *dso = (device const uint *)((device const uchar *)down_so +
						       ulong(td.local_exp) * p.g_so_stride);

	const uint sg   = tid >> 5;
	const uint lane = tid & 31u;
	for (uint row = sg; row < td.m_len; row += 4u) {
		const ulong row_off = ulong(td.m_start + row) * ulong(p.R);
		float v[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			v[i] = (r < p.R) ? sorted_out[row_off + ulong(r)] : 0.0f;
		}
		fitq_simd_rot_out_128(v, dso, b0, p.R, dro, lane);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			if (r < p.R)
				sorted_out[row_off + ulong(r)] = v[i];
		}
	}
}

#endif /* CINDER_ENGINE_QUANT_FITQ_MOE_GROUPED_METAL */
