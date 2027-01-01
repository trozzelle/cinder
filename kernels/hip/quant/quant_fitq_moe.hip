/*
 * Cinder: kernels/hip/quant/quant_fitq_moe.hip
 *
 * FITQ HIP 7 per-(token, slot) MoE input rotation, gate+up SwiGLU,
 * and down weighted reduction kernels (uniform & mixed experts).
 */
#ifndef CINDER_QUANT_FITQ_MOE_HIP
#define CINDER_QUANT_FITQ_MOE_HIP

#include "hip/core/hip_common.hip"

/* 6. MoE per-(token, slot) input rotation pre-pass (uniform & mixed experts) */
/*    Grid: (max_blocks, n_tokens * top_k, 1), Block: (32..256, 1, 1)         */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void fitq_rotate_in_moe(
	const float    *X_in,
	const uint8_t  *W_exp,
	const uint32_t *sign_in,
	const int32_t  *expert_ids,
	float          *X_rot,
	uint64_t        w_exp_stride,
	uint64_t        si_exp_stride,
	uint32_t        n_tokens,
	uint32_t        top_k,
	uint32_t        K,
	uint32_t        tok_offset,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        base_flags,
	uint32_t        is_mixed,
	uint32_t        input_is_per_slot,
	uint32_t        out_elem_offset)
{
	const uint32_t local_tk = blockIdx.y;
	if (local_tk >= n_tokens * top_k)
		return;
	const uint32_t tok_local = local_tk / top_k;
	const uint32_t slot      = local_tk - tok_local * top_k;
	const uint32_t global_tk = (tok_offset + tok_local) * top_k + slot;
	const int32_t  exp_id    = expert_ids[global_tk];
	if (exp_id < static_cast<int32_t>(exp_start) || exp_id >= static_cast<int32_t>(exp_end))
		return;
	const uint32_t local_exp = static_cast<uint32_t>(exp_id) - exp_start;
	const uint32_t tid       = threadIdx.x;

	uint32_t flags = base_flags;
	if (is_mixed != 0u) {
		const FitqHipExpertMeta *em = reinterpret_cast<const FitqHipExpertMeta *>(
			W_exp + static_cast<uint64_t>(local_exp) * w_exp_stride);
		flags = em->flags;
	}
	const uint32_t rot_in = 1u << ((flags >> 6) & 0xFu);
	const float   *xrow   = (input_is_per_slot != 0u)
					? (X_in + static_cast<uint64_t>(global_tk) * K)
					: (X_in + static_cast<uint64_t>(tok_offset + tok_local) * K);
	float         *orow   = X_rot + static_cast<uint64_t>(out_elem_offset) + static_cast<uint64_t>(local_tk) * K;

	const uint32_t tg_size = blockDim.x;
	if (rot_in <= 1u) {
		if (blockIdx.x == 0u) {
			for (uint32_t i = tid; i < K; i += tg_size)
				orow[i] = xrow[i];
		}
		return;
	}

	const uint32_t *si = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(sign_in) + static_cast<uint64_t>(local_exp) * si_exp_stride);
	if (rot_in <= 128u) {
		const uint32_t n_chunks = (K + 127u) >> 7;
		const uint32_t n_waves  = tg_size >> 5;
		const uint32_t sg       = tid >> 5;
		const uint32_t lane     = tid & 31u;
		for (uint32_t c = blockIdx.x * n_waves + sg; c < n_chunks; c += gridDim.x * n_waves)
			fitq_wave32_rot_in_chunk128(xrow, si, orow, c << 7, K, rot_in, 1u, lane);
		return;
	}

	extern __shared__ float sh[];
	const uint32_t n_blocks = K / rot_in;
	for (uint32_t blk_idx = blockIdx.x; blk_idx < n_blocks; blk_idx += gridDim.x) {
		const uint32_t b0 = blk_idx * rot_in;
		fitq_lds_fwht_large_store(sh, xrow, si, orow, b0, rot_in, 1u, tid, tg_size);
		__syncthreads();
	}
}

/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_gate_up_gemv_fitq(
	const float    *X_rot,
	const uint8_t  *gate_w,
	const uint16_t *gate_s,
	const uint8_t  *up_w,
	const uint16_t *up_s,
	const int32_t  *expert_ids,
	float          *raw_out,
	uint64_t        g_w_stride,
	uint64_t        g_s_stride,
	uint64_t        u_w_stride,
	uint64_t        u_s_stride,
	uint32_t        n_tokens,
	uint32_t        top_k,
	uint32_t        K,
	uint32_t        R,
	uint32_t        tok_offset,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        fused_gate_up,
	uint32_t        g_flags,
	uint32_t        g_w_row_bytes,
	uint32_t        g_w_words,
	float           g_unit_f32,
	uint32_t        u_flags,
	uint32_t        u_w_row_bytes,
	uint32_t        u_w_words,
	float           u_unit_f32,
	uint32_t        up_x_elem_offset,
	uint32_t        x_is_per_token)
{
	const uint32_t local_tk = blockIdx.y;
	if (local_tk >= n_tokens * top_k)
		return;
	const uint32_t row0       = blockIdx.x * 16u;
	const uint32_t total_rows = 2u * R;
	if (row0 >= total_rows)
		return;
	const uint32_t tok_local = local_tk / top_k;
	const uint32_t slot      = local_tk - tok_local * top_k;
	const uint32_t global_tk = (tok_offset + tok_local) * top_k + slot;
	const int32_t  exp_id    = expert_ids[global_tk];
	if (exp_id < static_cast<int32_t>(exp_start) || exp_id >= static_cast<int32_t>(exp_end))
		return;
	const uint32_t local_exp = static_cast<uint32_t>(exp_id) - exp_start;
	const uint32_t sg        = threadIdx.x >> 5;
	const uint32_t lane      = threadIdx.x & 31u;
	const bool     use_up   = (fused_gate_up == 0u) && (row0 >= R);
	const uint32_t mat_row0 = use_up ? (row0 - R) : row0;
	const float   *xrow     = (x_is_per_token != 0u)
					  ? (X_rot + static_cast<uint64_t>(tok_offset + tok_local) * K)
					  : (use_up ? (X_rot + static_cast<uint64_t>(up_x_elem_offset) +
						       static_cast<uint64_t>(local_tk) * K)
						    : (X_rot + static_cast<uint64_t>(local_tk) * K));

	const FitqHipExpertSlice e = !use_up
		? fitq_resolve_expert(gate_w, g_w_stride, local_exp, g_flags, g_w_row_bytes, g_w_words, g_unit_f32, K)
		: fitq_resolve_expert(up_w, u_w_stride, local_exp, u_flags, u_w_row_bytes, u_w_words, u_unit_f32, K);
	const uint16_t *es = !use_up
		? reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(gate_s) +
						     static_cast<uint64_t>(local_exp) * g_s_stride)
		: reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(up_s) +
						     static_cast<uint64_t>(local_exp) * u_s_stride);

	__shared__ float sh_acc[64];
	float *dst_row = raw_out + static_cast<uint64_t>(local_tk) * total_rows;
	fitq_dot_16rows_wg(e.w, es, xrow, dst_row, dst_row, 0u,
			   mat_row0, row0, K, e.row_bytes, e.kind, e.code, e.unit_f32, e.w_words,
			   sg, blockDim.x >> 5, lane, sh_acc);
}

/* -------------------------------------------------------------------------- */
/* 7b. L2-resident MoE gate+up rot_out + SwiGLU epilogue                      */
/*     Grid: (ceil(R / 128), n_tokens * top_k, 1), Block: (32, 1, 1)          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(32) void moe_gate_up_swiglu_fitq(
	const float    *raw_in,
	const uint8_t  *gate_w,
	const uint32_t *gate_so,
	const uint8_t  *up_w,
	const uint32_t *up_so,
	const int32_t  *expert_ids,
	float          *moe_act,
	uint64_t        g_w_stride,
	uint64_t        g_so_stride,
	uint64_t        u_w_stride,
	uint64_t        u_so_stride,
	uint32_t        n_tokens,
	uint32_t        top_k,
	uint32_t        R,
	uint32_t        tok_offset,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        fused_gate_up,
	uint32_t        g_flags,
	uint32_t        u_flags)
{
	const uint32_t local_tk = blockIdx.y;
	if (local_tk >= n_tokens * top_k)
		return;
	const uint32_t tok_local = local_tk / top_k;
	const uint32_t slot      = local_tk - tok_local * top_k;
	const uint32_t global_tk = (tok_offset + tok_local) * top_k + slot;
	const int32_t  exp_id    = expert_ids[global_tk];
	if (exp_id < static_cast<int32_t>(exp_start) || exp_id >= static_cast<int32_t>(exp_end))
		return;
	const uint32_t local_exp = static_cast<uint32_t>(exp_id) - exp_start;

	const uint32_t b0 = blockIdx.x * 128u;
	if (b0 >= R)
		return;

	const uint32_t  gro = fitq_expert_rot_out(gate_w, g_w_stride, local_exp, g_flags);
	const uint32_t *gso = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(gate_so) +
								 static_cast<uint64_t>(local_exp) * g_so_stride);
	const uint32_t  uro = (fused_gate_up != 0u) ? gro
						    : fitq_expert_rot_out(up_w, u_w_stride, local_exp, u_flags);
	const uint32_t *uso = (fused_gate_up != 0u)
		? gso
		: reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(up_so) +
						     static_cast<uint64_t>(local_exp) * u_so_stride);

	const uint32_t total_rows = 2u * R;
	const float   *src_row    = raw_in + static_cast<uint64_t>(local_tk) * total_rows;
	const uint32_t up_row_off = R;
	const uint32_t up_delta   = (fused_gate_up != 0u && uro > 1u) ? (up_row_off & (uro - 1u)) : 0u;
	const uint32_t lane = threadIdx.x & 31u;
	if (up_delta == 0u) {
		float vg[4], vu[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			vg[i] = (r < R) ? src_row[r] : 0.0f;
			vu[i] = (r < R) ? src_row[up_row_off + r] : 0.0f;
		}
		fitq_wave32_rot_out_128(vg, gso, b0, R, gro, lane);
		fitq_wave32_rot_out_128(vu, uso, (fused_gate_up != 0u) ? (up_row_off + b0) : b0,
					(fused_gate_up != 0u) ? total_rows : R, uro, lane);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			if (r < R)
				moe_act[static_cast<uint64_t>(global_tk) * R + r] = silu_f32(vg[i]) * vu[i];
		}
		return;
	}

	/* Fused gate_up where rot_out crosses the gate/up boundary (R % rot_out != 0). */
	float          vg[4], u0[4], u1[4];
	const uint32_t u_aligned = (up_row_off + b0) & ~(uro - 1u);
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t rg = b0 + (lane << 2) + i;
		const uint32_t r0 = u_aligned + (lane << 2) + i;
		const uint32_t r1 = u_aligned + 128u + (lane << 2) + i;
		vg[i] = (rg < total_rows) ? src_row[rg] : 0.0f;
		u0[i] = (r0 < total_rows) ? src_row[r0] : 0.0f;
		u1[i] = (r1 < total_rows) ? src_row[r1] : 0.0f;
	}
	fitq_wave32_rot_out_128(vg, gso, b0, total_rows, gro, lane);
	fitq_wave32_rot_out_128(u0, uso, u_aligned, total_rows, uro, lane);
	fitq_wave32_rot_out_128(u1, uso, u_aligned + 128u, total_rows, uro, lane);

	__shared__ float sh_u[256];
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		sh_u[(lane << 2) + i]        = u0[i];
		sh_u[128u + (lane << 2) + i] = u1[i];
	}
	__syncthreads();
#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t rg = b0 + (lane << 2) + i;
		if (rg < R)
			moe_act[static_cast<uint64_t>(global_tk) * R + rg] =
				silu_f32(vg[i]) * sh_u[up_delta + (lane << 2) + i];
	}
}

/* -------------------------------------------------------------------------- */
/* 8a. High-occupancy MoE down raw GEMV -> raw_out[local_tk, R]               */
/*     Grid: (R / 16, n_tokens * top_k, 1), Block: (32 or 128, 1, 1)          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_down_gemv_fitq(
	const float    *act_rot,
	const uint8_t  *down_w,
	const uint16_t *down_s,
	const int32_t  *expert_ids,
	float          *raw_out,
	uint64_t        w_stride,
	uint64_t        s_stride,
	uint32_t        n_tokens,
	uint32_t        top_k,
	uint32_t        K,
	uint32_t        R,
	uint32_t        tok_offset,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        flags,
	uint32_t        w_row_bytes,
	uint32_t        w_words,
	float           unit_f32,
	uint32_t        act_is_global_tk)
{
	const uint32_t local_tk = blockIdx.y;
	if (local_tk >= n_tokens * top_k)
		return;
	const uint32_t row0 = blockIdx.x * 16u;
	if (row0 >= R)
		return;
	const uint32_t tok_local = local_tk / top_k;
	const uint32_t slot      = local_tk - tok_local * top_k;
	const uint32_t global_tk = (tok_offset + tok_local) * top_k + slot;
	const int32_t  exp_id    = expert_ids[global_tk];
	if (exp_id < static_cast<int32_t>(exp_start) || exp_id >= static_cast<int32_t>(exp_end))
		return;
	const uint32_t local_exp = static_cast<uint32_t>(exp_id) - exp_start;
	const uint32_t sg        = threadIdx.x >> 5;
	const uint32_t lane      = threadIdx.x & 31u;
	const FitqHipExpertSlice d = fitq_resolve_expert(down_w, w_stride, local_exp, flags,
							 w_row_bytes, w_words, unit_f32, K);
	const uint16_t *ds = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(down_s) +
								static_cast<uint64_t>(local_exp) * s_stride);

	const uint32_t act_tk  = (act_is_global_tk != 0u) ? global_tk : local_tk;
	const float   *xrow    = act_rot + static_cast<uint64_t>(act_tk) * K;
	__shared__ float sh_acc[64];
	float         *dst_row = raw_out + static_cast<uint64_t>(local_tk) * R;
	fitq_dot_16rows_wg(d.w, ds, xrow, dst_row, dst_row, 0u,
			   row0, row0, K, d.row_bytes, d.kind, d.code, d.unit_f32, d.w_words,
			   sg, blockDim.x >> 5, lane, sh_acc);
}

/* -------------------------------------------------------------------------- */
/* 8b. L2-resident MoE down rot_out + atomic-free weighted reduction          */
/*     Grid: (ceil(R / 128), n_tokens, 1), Block: (32, 1, 1)                  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(32) void moe_down_weighted_reduce_fitq(
	const float    *raw_in,
	const uint8_t  *down_w,
	const uint32_t *down_so,
	const int32_t  *expert_ids,
	const float    *expert_weights,
	float          *out_buf,
	uint64_t        w_stride,
	uint64_t        so_stride,
	uint32_t        n_tokens,
	uint32_t        top_k,
	uint32_t        R,
	uint32_t        tok_offset,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        flags)
{
	const uint32_t tok_local = blockIdx.y;
	if (tok_local >= n_tokens)
		return;
	const uint32_t b0 = blockIdx.x * 128u;
	if (b0 >= R)
		return;

	const uint32_t lane       = threadIdx.x & 31u;
	const uint32_t tok_global = tok_offset + tok_local;
	float          accum[4]   = {0.0f, 0.0f, 0.0f, 0.0f};

	for (uint32_t slot = 0u; slot < top_k; slot++) {
		const uint32_t global_tk = tok_global * top_k + slot;
		const int32_t  exp_id    = expert_ids[global_tk];
		if (exp_id < static_cast<int32_t>(exp_start) || exp_id >= static_cast<int32_t>(exp_end))
			continue;
		const uint32_t local_exp = static_cast<uint32_t>(exp_id) - exp_start;
		const uint32_t local_tk  = tok_local * top_k + slot;

		const uint32_t  dro = fitq_expert_rot_out(down_w, w_stride, local_exp, flags);
		const uint32_t *dso = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(down_so) +
									 static_cast<uint64_t>(local_exp) * so_stride);

		const float *src_row = raw_in + static_cast<uint64_t>(local_tk) * R;
		float        v[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			v[i] = (r < R) ? src_row[r] : 0.0f;
		}
		fitq_wave32_rot_out_128(v, dso, b0, R, dro, lane);
		const float ew = expert_weights[global_tk];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++)
			accum[i] = fmaf(ew, v[i], accum[i]);
	}

#pragma unroll
	for (uint32_t i = 0u; i < 4u; i++) {
		const uint32_t r = b0 + (lane << 2) + i;
		if (r < R)
			out_buf[static_cast<uint64_t>(tok_global) * R + r] = accum[i];
	}
}


#endif /* CINDER_QUANT_FITQ_MOE_HIP */
