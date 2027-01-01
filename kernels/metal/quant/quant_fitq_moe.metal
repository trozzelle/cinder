/*
 * Cinder: kernels/metal/quant/quant_fitq_moe.metal
 *
 * FITQ Metal 3.1 per-(token, slot) MoE input rotation, gate+up SwiGLU,
 * and down weighted reduction kernels (uniform & mixed experts).
 */
#ifndef CINDER_ENGINE_QUANT_FITQ_MOE_METAL
#define CINDER_ENGINE_QUANT_FITQ_MOE_METAL

/* 6. MoE per-(token, slot) input rotation pre-pass (uniform & mixed experts) */
/*    Grid: (max_blocks, n_tokens * top_k, 1), Threads: (256, 1, 1)           */
/* -------------------------------------------------------------------------- */

kernel void fitq_rotate_in_moe(device const float              *X_in       [[buffer(0)]],
			       device const uchar              *W_exp      [[buffer(1)]],
			       device const uint               *sign_in    [[buffer(2)]],
			       device const int                *expert_ids [[buffer(3)]],
			       device float                    *X_rot      [[buffer(4)]],
			       constant MetalFitqMoeRotateParams &p        [[buffer(5)]],
			       threadgroup float                 *sh       [[threadgroup(0)]],
			       uint2 tgid                                  [[threadgroup_position_in_grid]],
			       uint2 ntg                                   [[threadgroups_per_grid]],
			       uint  tid                                   [[thread_index_in_threadgroup]],
			       uint2 tg_dim                                [[threads_per_threadgroup]])
{
	const uint tg_size  = tg_dim.x;
	const uint local_tk = tgid.y;
	if (local_tk >= p.n_tokens * p.top_k)
		return;
	const uint tok_local = local_tk / p.top_k;
	const uint slot      = local_tk - tok_local * p.top_k;
	const uint global_tk = (p.tok_offset + tok_local) * p.top_k + slot;
	const int  exp_id    = expert_ids[global_tk];
	if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
		return;
	const uint local_exp = uint(exp_id) - p.exp_start;

	uint flags = p.base_flags;
	if (p.is_mixed != 0u) {
		device const FitqDeviceExpertMeta *em =
			(device const FitqDeviceExpertMeta *)(W_exp + ulong(local_exp) * p.w_exp_stride);
		flags = em->flags;
	}
	const uint rot_in = 1u << ((flags >> 6) & 0xFu);
	device const float *xrow = (p.input_is_per_slot != 0u)
		? (X_in + ulong(global_tk) * ulong(p.K))
		: (X_in + ulong(p.tok_offset + tok_local) * ulong(p.K));
	device float *orow = X_rot + ulong(p.out_elem_offset) + ulong(local_tk) * ulong(p.K);

	if (rot_in <= 1u) {
		if (tgid.x == 0u) {
			for (uint i = tid; i < p.K; i += tg_size)
				orow[i] = xrow[i];
		}
		return;
	}

	device const uint *si = (device const uint *)((device const uchar *)sign_in +
						      ulong(local_exp) * p.si_exp_stride);
	if (rot_in <= 128u) {
		const uint n_chunks = (p.K + 127u) >> 7;
		const uint n_waves  = tg_size >> 5;
		const uint sg       = tid >> 5;
		const uint lane     = tid & 31u;
		for (uint c = tgid.x * n_waves + sg; c < n_chunks; c += ntg.x * n_waves)
			fitq_simd_rot_in_128(xrow, si, orow, c << 7, p.K, rot_in, 1u, lane);
		return;
	}

	const uint n_blocks = p.K / rot_in;
	for (uint blk_idx = tgid.x; blk_idx < n_blocks; blk_idx += ntg.x) {
		const uint b0 = blk_idx * rot_in;
		fitq_tg_fwht_large_store(sh, xrow, si, orow, b0, rot_in, 1u, tid, tg_size);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}


/* 7. MoE gate+up SwiGLU (separate or fused_gate_up, uniform or mixed)        */
/*    Grid: (ceil(R / 128), n_tokens * top_k, 1), Threads: (32, 1, 1)         */
/* -------------------------------------------------------------------------- */


kernel void moe_gate_up_gemv_fitq(device const float          *X_rot      [[buffer(0)]],
				  device const uchar          *gate_w     [[buffer(1)]],
				  device const half           *gate_s     [[buffer(2)]],
				  device const uchar          *up_w       [[buffer(3)]],
				  device const half           *up_s       [[buffer(4)]],
				  device const int            *expert_ids [[buffer(5)]],
				  device float                *raw_out    [[buffer(6)]],
				  constant MetalFitqMoeParams &p          [[buffer(7)]],
				  uint2 tgid                              [[threadgroup_position_in_grid]],
				  uint  sg                                [[simdgroup_index_in_threadgroup]],
				  uint  lane                              [[thread_index_in_simdgroup]],
				  uint2 tpg                               [[threads_per_threadgroup]])
{
	const uint local_tk = tgid.y;
	if (local_tk >= p.n_tokens * p.top_k)
		return;
	const uint row0 = tgid.x * 16u;
	const uint total_rows = 2u * p.R;
	if (row0 >= total_rows)
		return;
	const uint tok_local = local_tk / p.top_k;
	const uint slot      = local_tk - tok_local * p.top_k;
	const uint global_tk = (p.tok_offset + tok_local) * p.top_k + slot;
	const int  exp_id    = expert_ids[global_tk];
	if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
		return;
	const uint local_exp = uint(exp_id) - p.exp_start;

	const bool use_up = (p.fused_gate_up == 0u) && (row0 >= p.R);
	const uint mat_row0 = use_up ? (row0 - p.R) : row0;
	device const float *xrow = (p.x_is_per_token != 0u)
		? (X_rot + ulong(p.tok_offset + tok_local) * ulong(p.K))
		: (use_up ? (X_rot + ulong(p.up_x_elem_offset) + ulong(local_tk) * ulong(p.K))
			  : (X_rot + ulong(local_tk) * ulong(p.K)));

	const FitqExpertSlice e = !use_up
		? fitq_resolve_expert(gate_w, p.g_w_stride, local_exp, p.g_flags,
				      p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K)
		: fitq_resolve_expert(up_w, p.u_w_stride, local_exp, p.u_flags,
				      p.u_w_row_bytes, p.u_w_words, p.u_unit_f32, p.K);
	device const half *es = !use_up
		? (device const half *)((device const uchar *)gate_s + ulong(local_exp) * p.g_s_stride)
		: (device const half *)((device const uchar *)up_s + ulong(local_exp) * p.u_s_stride);
	threadgroup float sh_acc[64];
	device float *dst_row = raw_out + ulong(local_tk) * ulong(total_rows);
	fitq_dot_16rows_tg(e.w, es, xrow, dst_row, dst_row, 0u,
			   mat_row0, row0, p.K, e.row_bytes, e.kind, e.code, e.unit_f32,
			   sg, tpg.x >> 5, lane, sh_acc);
}

/* -------------------------------------------------------------------------- */
/* 7b. L2-resident MoE gate+up rot_out + SwiGLU epilogue                      */
/*     Grid: (ceil(R / 128), n_tokens * top_k, 1), Threads: (32, 1, 1)        */
/* -------------------------------------------------------------------------- */

kernel void moe_gate_up_swiglu_fitq(device const float          *raw_in     [[buffer(0)]],
				    device const uchar          *gate_w     [[buffer(1)]],
				    device const uint           *gate_so    [[buffer(2)]],
				    device const uchar          *up_w       [[buffer(3)]],
				    device const uint           *up_so      [[buffer(4)]],
				    device const int            *expert_ids [[buffer(5)]],
				    device float                *moe_act    [[buffer(6)]],
				    constant MetalFitqMoeParams &p          [[buffer(7)]],
				    uint2 tgid                              [[threadgroup_position_in_grid]],
				    uint  lane                              [[thread_index_in_simdgroup]])
{
	const uint local_tk = tgid.y;
	if (local_tk >= p.n_tokens * p.top_k)
		return;
	const uint tok_local = local_tk / p.top_k;
	const uint slot      = local_tk - tok_local * p.top_k;
	const uint global_tk = (p.tok_offset + tok_local) * p.top_k + slot;
	const int  exp_id    = expert_ids[global_tk];
	if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
		return;
	const uint local_exp = uint(exp_id) - p.exp_start;

	const uint b0 = tgid.x * 128u;
	if (b0 >= p.R)
		return;

	const uint gro = fitq_expert_rot_out(gate_w, p.g_w_stride, local_exp, p.g_flags);
	device const uint *gso = (device const uint *)((device const uchar *)gate_so + ulong(local_exp) * p.g_so_stride);
	const uint uro = (p.fused_gate_up != 0u) ? gro
						 : fitq_expert_rot_out(up_w, p.u_w_stride, local_exp, p.u_flags);
	device const uint *uso = (p.fused_gate_up != 0u)
		? gso
		: (device const uint *)((device const uchar *)up_so + ulong(local_exp) * p.u_so_stride);

	const uint total_rows = 2u * p.R;
	device const float *raw_row = raw_in + ulong(local_tk) * ulong(total_rows);
	const uint up_row_off = (p.fused_gate_up != 0u) ? p.R : 0u;
	const uint up_delta   = (p.fused_gate_up != 0u && uro > 1u) ? (up_row_off & (uro - 1u)) : 0u;

	if (up_delta == 0u) {
		float vg[4], vu[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			vg[i] = (r < p.R) ? raw_row[r] : 0.0f;
			vu[i] = (r < p.R) ? raw_row[p.R + r] : 0.0f;
		}
		fitq_simd_rot_out_128(vg, gso, b0, p.R, gro, lane);
		fitq_simd_rot_out_128(vu, uso, up_row_off + b0,
				      (p.fused_gate_up != 0u) ? total_rows : p.R, uro, lane);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			if (r < p.R)
				moe_act[ulong(global_tk) * ulong(p.R) + ulong(r)] = silu_f32(vg[i]) * vu[i];
		}
		return;
	}

	/* Fused gate_up where rot_out crosses the gate/up boundary (R % rot_out != 0) */
	float vg[4], u0[4], u1[4];
	const uint u_aligned = (up_row_off + b0) & ~(uro - 1u);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint rg = b0 + (lane << 2) + i;
		const uint r0 = u_aligned + (lane << 2) + i;
		const uint r1 = u_aligned + 128u + (lane << 2) + i;
		vg[i] = (rg < total_rows) ? raw_row[rg] : 0.0f;
		u0[i] = (r0 < total_rows) ? raw_row[r0] : 0.0f;
		u1[i] = (r1 < total_rows) ? raw_row[r1] : 0.0f;
	}
	fitq_simd_rot_out_128(vg, gso, b0, total_rows, gro, lane);
	fitq_simd_rot_out_128(u0, uso, u_aligned, total_rows, uro, lane);
	fitq_simd_rot_out_128(u1, uso, u_aligned + 128u, total_rows, uro, lane);

	threadgroup float sh_u[256];
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		sh_u[(lane << 2) + i]        = u0[i];
		sh_u[128u + (lane << 2) + i] = u1[i];
	}
	simdgroup_barrier(mem_flags::mem_threadgroup);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint r = b0 + (lane << 2) + i;
		if (r < p.R)
			moe_act[ulong(global_tk) * ulong(p.R) + ulong(r)] =
				silu_f32(vg[i]) * sh_u[up_delta + (lane << 2) + i];
	}
}

/* -------------------------------------------------------------------------- */
/* 8a. High-occupancy parallel MoE down GEMV -> raw_out[local_tk, d_model]    */
/*     Grid: (R / 16, n_tokens * top_k, 1), Threads: (32 or 128, 1, 1)        */
/* -------------------------------------------------------------------------- */

kernel void moe_down_gemv_fitq(device const float          *act_rot    [[buffer(0)]],
			       device const uchar          *down_w     [[buffer(1)]],
			       device const half           *down_s     [[buffer(2)]],
			       device const int            *expert_ids [[buffer(3)]],
			       device float                *raw_out    [[buffer(4)]],
			       constant MetalFitqMoeParams &p          [[buffer(5)]],
			       uint2 tgid                              [[threadgroup_position_in_grid]],
			       uint  sg                                [[simdgroup_index_in_threadgroup]],
			       uint  lane                              [[thread_index_in_simdgroup]],
			       uint2 tpg                               [[threads_per_threadgroup]])
{
	const uint local_tk = tgid.y;
	if (local_tk >= p.n_tokens * p.top_k)
		return;
	const uint row0 = tgid.x * 16u;
	if (row0 >= p.R)
		return;
	const uint tok_local = local_tk / p.top_k;
	const uint slot      = local_tk - tok_local * p.top_k;
	const uint global_tk = (p.tok_offset + tok_local) * p.top_k + slot;
	const int  exp_id    = expert_ids[global_tk];
	if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
		return;
	const uint local_exp = uint(exp_id) - p.exp_start;

	device const float *xrow = act_rot + ulong((p.x_is_per_token != 0u) ? global_tk : local_tk) * ulong(p.K);
	const FitqExpertSlice d = fitq_resolve_expert(down_w, p.g_w_stride, local_exp, p.g_flags,
						      p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K);
	device const half *ds = (device const half *)((device const uchar *)down_s + ulong(local_exp) * p.g_s_stride);
	threadgroup float sh_acc[64];
	device float *dst_row = raw_out + ulong(local_tk) * ulong(p.R);
	fitq_dot_16rows_tg(d.w, ds, xrow, dst_row, dst_row, 0u,
			   row0, row0, p.K, d.row_bytes, d.kind, d.code, d.unit_f32,
			   sg, tpg.x >> 5, lane, sh_acc);
}

/* -------------------------------------------------------------------------- */
/* 8b. L2-resident MoE down rot_out + atomic-free weighted reduction          */
/*     Grid: (ceil(R / 128), n_tokens, 1), Threads: (32, 1, 1)                */
/* -------------------------------------------------------------------------- */

kernel void moe_down_weighted_reduce_fitq(device const float          *raw_in         [[buffer(0)]],
					  device const uchar          *down_w         [[buffer(1)]],
					  device const uint           *down_so        [[buffer(2)]],
					  device const int            *expert_ids     [[buffer(3)]],
					  device const float          *expert_weights [[buffer(4)]],
					  device float                *out_buf        [[buffer(5)]],
					  constant MetalFitqMoeParams &p              [[buffer(6)]],
					  uint2 tgid                                  [[threadgroup_position_in_grid]],
					  uint  lane                                  [[thread_index_in_simdgroup]])
{
	const uint tok_local = tgid.y;
	if (tok_local >= p.n_tokens)
		return;
	const uint b0 = tgid.x * 128u;
	if (b0 >= p.R)
		return;

	float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	const uint tok_global = p.tok_offset + tok_local;

	for (uint slot = 0u; slot < p.top_k; slot++) {
		const uint global_tk = tok_global * p.top_k + slot;
		const int  exp_id    = expert_ids[global_tk];
		if (exp_id < int(p.exp_start) || exp_id >= int(p.exp_end))
			continue;
		const uint local_exp = uint(exp_id) - p.exp_start;
		const uint local_tk  = tok_local * p.top_k + slot;

		const uint dro = fitq_expert_rot_out(down_w, p.g_w_stride, local_exp, p.g_flags);
		device const uint  *dso     = (device const uint *)((device const uchar *)down_so + ulong(local_exp) * p.g_so_stride);
		device const float *raw_row = raw_in + ulong(local_tk) * ulong(p.R);
		float v[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint r = b0 + (lane << 2) + i;
			v[i] = (r < p.R) ? raw_row[r] : 0.0f;
		}
		fitq_simd_rot_out_128(v, dso, b0, p.R, dro, lane);
		const float ew = expert_weights[global_tk];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++)
			accum[i] = fma(ew, v[i], accum[i]);
	}

	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint r = b0 + (lane << 2) + i;
		if (r < p.R)
			out_buf[ulong(tok_global) * ulong(p.R) + ulong(r)] = accum[i];
	}
}


#endif /* CINDER_ENGINE_QUANT_FITQ_MOE_METAL */
