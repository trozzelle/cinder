/*
 * Cinder: engine/kernels/metal4_quant_fitq.metal
 *
 * Metal 4 MetalPerformancePrimitives matmul2d kernel for native FITQ v1.0
 * (WeightFormat::Fitq: packed t2..t6 and plain8):
 *   matmul_fitq_mpp  dense 64 x 64 matrix-core prefill
 *
 * Reuses fitq_load_b_tile from quant_fitq.metal (via CINDER_METAL4_COMPANION)
 * and metal_mpp_gemm_store from metal4_mpp.metal. When rot_out > 1, bias and
 * inverse output rotation run in the follow-up fitq_rotate_out epilogue.
 */
#ifndef CINDER_ENGINE_METAL4_QUANT_FITQ_METAL
#define CINDER_ENGINE_METAL4_QUANT_FITQ_METAL

#include "quant_fitq.metal"

struct MetalMppFitqTile {
	device const uchar *W;
	device const half  *s_row;
	uint                row_first;
	uint                n_valid;
	uint                K;
	uint                w_row_bytes;
	uint                kind;
	uint                code;
	float               unit_f32;
	uint                w_words;

	void load(threadgroup half *sh_B, uint k0, uint tid) thread const
	{
		fitq_load_b_tile<half, MPP_LD>(sh_B, W, s_row, row_first, n_valid, k0, K,
					       w_row_bytes, kind, code, unit_f32, w_words, tid);
	}
};

kernel void matmul_fitq_mpp(device const float           *X_rot [[buffer(0)]],
			    device const uchar           *W     [[buffer(1)]],
			    device const half            *s_row [[buffer(2)]],
			    device const float           *bias  [[buffer(3)]],
			    device float                 *Y     [[buffer(4)]],
			    constant MetalFitqMatmulParams &p   [[buffer(5)]],
			    uint2 tgid                          [[threadgroup_position_in_grid]],
			    uint  tid                           [[thread_index_in_threadgroup]])
{
	threadgroup half sh_A[MPP_TILE_ELEMS];
	threadgroup half sh_B[MPP_TILE_ELEMS];
	const uint n0 = tgid.x * MPP_BN;
	const uint m0 = tgid.y * MPP_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;
	const MetalMppFitqTile bl{W, s_row, n0, min(MPP_BN, p.R - n0), p.K,
				  p.w_row_bytes, p.kind, p.code, p.unit_f32, p.w_words};
	const uint add_bias_now = (p.rot_out <= 1u) ? p.has_bias : 0u;
	metal_mpp_gemm_store<half>(sh_A, sh_B, X_rot, m0, p.n_tokens, p.K,
				   bl, Y, bias, add_bias_now, n0, p.R, tid);
}

kernel void moe_grouped_gate_up_fitq_mpp(device const float            *X_rot    [[buffer(0)]],
					 device const uchar            *gate_w   [[buffer(1)]],
					 device const half             *gate_s   [[buffer(2)]],
					 device const uchar            *up_w     [[buffer(3)]],
					 device const half             *up_s     [[buffer(4)]],
					 device const MetalMoeTileDesc *tile_map [[buffer(5)]],
					 device float                  *raw_gate [[buffer(6)]],
					 device float                  *raw_up   [[buffer(7)]],
					 constant MetalFitqMoeParams   &p        [[buffer(8)]],
					 uint2 tgid                              [[threadgroup_position_in_grid]],
					 uint  tid                               [[thread_index_in_threadgroup]])
{
	threadgroup half sh_A[MPP_TILE_ELEMS];
	threadgroup half sh_Bg[MPP_TILE_ELEMS];
	threadgroup half sh_Bu[MPP_TILE_ELEMS];
	const uint n0 = tgid.x * MPP_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u)
		return;

	device const uchar *gw = nullptr, *uw = nullptr;
	uint gk = 0u, gc = 0u, gro = 1u, grb = 0u, gww = 0u;
	uint uk = 0u, uc = 0u, uro = 1u, urb = 0u, uww = 0u;
	float gunit = 1.0f, uunit = 1.0f;
	fitq_resolve_expert(gate_w, p.g_w_stride, td.local_exp, p.g_flags,
			    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
			    gw, gk, gc, gro, grb, gww, gunit);
	device const half *gs = (device const half *)((device const uchar *)gate_s +
						      ulong(td.local_exp) * p.g_s_stride);
	device const half *us = gs;
	if (p.fused_gate_up != 0u) {
		uw = gw; uk = gk; uc = gc; uro = gro; urb = grb; uww = gww; uunit = gunit;
	} else {
		fitq_resolve_expert(up_w, p.u_w_stride, td.local_exp, p.u_flags,
				    p.u_w_row_bytes, p.u_w_words, p.u_unit_f32, p.K,
				    uw, uk, uc, uro, urb, uww, uunit);
		us = (device const half *)((device const uchar *)up_s +
					   ulong(td.local_exp) * p.u_s_stride);
	}

	const uint n_valid = min(MPP_BN, p.R - n0);
	const uint ur0     = (p.fused_gate_up != 0u) ? (p.R + n0) : n0;
	const MetalMppFitqTile gate_bl{gw, gs, n0, n_valid, p.K, grb, gk, gc, gunit, gww};
	const MetalMppFitqTile up_bl{uw, us, ur0, n_valid, p.K, urb, uk, uc, uunit, uww};

	device const float *Xg    = X_rot + ulong(td.m_start) * ulong(p.K);
	device float       *dst_g = raw_gate + ulong(td.m_start) * ulong(p.R);
	const bool fuse_swiglu    = (p.up_x_elem_offset == 0u) &&
				    ((p.g_flags & FITQ_FLAG_MIXED_EXP) == 0u) &&
				    ((p.u_flags & FITQ_FLAG_MIXED_EXP) == 0u) &&
				    (gro <= 1u) && (uro <= 1u);
	if (fuse_swiglu) {
		metal_mpp_gemm_swiglu_store<half>(sh_A, sh_Bg, sh_Bu, Xg, 0u, td.m_len, p.K,
						  gate_bl, up_bl, dst_g, n0, p.R, tid);
		return;
	}

	device float *dst_u = raw_up + ulong(td.m_start) * ulong(p.R);
	if (p.up_x_elem_offset != 0u) {
		device const float *Xu = X_rot + ulong(p.up_x_elem_offset) + ulong(td.m_start) * ulong(p.K);
		metal_mpp_gemm_store<half>(sh_A, sh_Bg, Xg, 0u, td.m_len, p.K,
					   gate_bl, dst_g, dst_g, 0u, n0, p.R, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mpp_gemm_store<half>(sh_A, sh_Bu, Xu, 0u, td.m_len, p.K,
					   up_bl, dst_u, dst_u, 0u, n0, p.R, tid);
		return;
	}
	using tile_t = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>;
	constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
		64, 64, 32, false, true, false,
		mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
	mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

	tile_t tA(sh_A, extents<int32_t, 32, 64>());
	tile_t tBg(sh_Bg, extents<int32_t, 32, 64>());
	tile_t tBu(sh_Bu, extents<int32_t, 32, 64>());
	auto cG = op.get_destination_cooperative_tensor<tile_t, tile_t, float>();
	auto cU = op.get_destination_cooperative_tensor<tile_t, tile_t, float>();

	#pragma unroll
	for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
		if (cG.is_valid_element(i))
			cG[i] = 0.0f;
	}
	#pragma unroll
	for (uint16_t i = 0; i < cU.get_capacity(); ++i) {
		if (cU.is_valid_element(i))
			cU[i] = 0.0f;
	}

	for (uint k0 = 0u; k0 < p.K; k0 += MPP_BK) {
		metal_mpp_load_a_tile<half>(sh_A, Xg, 0u, k0, td.m_len, p.K, tid);
		gate_bl.load(sh_Bg, k0, tid);
		up_bl.load(sh_Bu, k0, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		op.run(tA, tBg, cG);
		op.run(tA, tBu, cU);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	#pragma unroll
	for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
		if (cG.is_valid_element(i)) {
			const auto idx = cG.get_multidimensional_index(i);
			const uint n   = n0 + uint(idx[0]);
			const uint m   = uint(idx[1]);
			if (m < td.m_len && n < p.R) {
				dst_g[ulong(m) * ulong(p.R) + ulong(n)] = cG[i];
				dst_u[ulong(m) * ulong(p.R) + ulong(n)] = cU[i];
			}
		}
	}
}

kernel void moe_grouped_down_fitq_mpp(device const float            *act_rot    [[buffer(0)]],
				      device const uchar            *down_w     [[buffer(1)]],
				      device const half             *down_s     [[buffer(2)]],
				      device const MetalMoeTileDesc *tile_map   [[buffer(3)]],
				      device float                  *sorted_out [[buffer(4)]],
				      constant MetalFitqMoeParams   &p          [[buffer(5)]],
				      uint2 tgid                                [[threadgroup_position_in_grid]],
				      uint  tid                                 [[thread_index_in_threadgroup]])
{
	threadgroup half sh_A[MPP_TILE_ELEMS];
	threadgroup half sh_B[MPP_TILE_ELEMS];
	const uint n0 = tgid.x * MPP_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	if (td.m_len == 0u)
		return;

	device const uchar *dw = nullptr;
	uint dk = 0u, dc = 0u, dro = 1u, drb = 0u, dww = 0u;
	float dunit = 1.0f;
	fitq_resolve_expert(down_w, p.g_w_stride, td.local_exp, p.g_flags,
			    p.g_w_row_bytes, p.g_w_words, p.g_unit_f32, p.K,
			    dw, dk, dc, dro, drb, dww, dunit);
	device const half *ds = (device const half *)((device const uchar *)down_s +
						      ulong(td.local_exp) * p.g_s_stride);

	const MetalMppFitqTile bl{dw, ds, n0, min(MPP_BN, p.R - n0), p.K, drb, dk, dc, dunit, dww};
	device const float *Xa  = act_rot + ulong(td.m_start) * ulong(p.K);
	device float       *dst = sorted_out + ulong(td.m_start) * ulong(p.R);
	metal_mpp_gemm_store<half>(sh_A, sh_B, Xa, 0u, td.m_len, p.K,
				   bl, dst, dst, 0u, n0, p.R, tid);
}

#endif /* CINDER_ENGINE_METAL4_QUANT_FITQ_METAL */
