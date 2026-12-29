/*
 * Cinder: engine/kernels/metal4_quant_fp4.metal
 *
 * Metal 4 MetalPerformancePrimitives matmul2d kernels for native FP4 E2M1
 * (WeightFormat::Fp4: NVFP4 block-16 F8E4M3 * optional F32 weight_scale_2,
 * and OCP MXFP4 block-32 U8 E8M0):
 *   matmul_fp4_mpp                       dense
 *   moe_grouped_gate_up_swiglu_fp4_mpp   token-grouped MoE gate/up (separate or fused)
 *   moe_grouped_down_fp4_mpp             token-grouped MoE down
 *
 * Reuses fp4_load_b_tile from quant_fp4.metal (CINDER_METAL4_COMPANION exposes
 * only the decoders and tile loader) and metal_mpp_gemm_* from metal4_mpp.metal.
 * Buffer bindings match the _mma kernels of the Metal 3.1 library; tiles are
 * [64 tokens x 64 rows] instead of [32 x 64].
 */
#ifndef CINDER_ENGINE_METAL4_QUANT_FP4_METAL
#define CINDER_ENGINE_METAL4_QUANT_FP4_METAL

#include "metal/quant/quant_fp4.metal"

/* B-operand provider for metal_mpp_gemm_store: 64 rows of one FP4 weight matrix / expert slab. */
struct MetalMppFp4Tile {
	device const uchar *W;
	device const uchar *scales;
	float               gscale;
	uint                row_first;
	uint                n_valid;
	uint                K;
	uint                w_row_bytes;
	uint                s_row_bytes;
	uint                is_mxfp4;

	void load(threadgroup half *sh_B, uint k0, uint tid) thread const
	{
		fp4_load_b_tile<half, MPP_LD>(sh_B, W, scales, gscale, row_first, n_valid, k0, K,
					      w_row_bytes, s_row_bytes, is_mxfp4, tid);
	}
};

kernel void matmul_fp4_mpp(device const float            *X       [[buffer(0)]],
			   device const uchar            *W       [[buffer(1)]],
			   device const uchar            *scales  [[buffer(2)]],
			   device const float            *g_scale [[buffer(3)]],
			   device const float            *bias    [[buffer(4)]],
			   device float                  *Y       [[buffer(5)]],
			   constant MetalFp4MatmulParams &p       [[buffer(6)]],
			   uint2 tgid                             [[threadgroup_position_in_grid]],
			   uint  tid                              [[thread_index_in_threadgroup]])
{
	threadgroup half sh_A[MPP_TILE_ELEMS];
	threadgroup half sh_B[MPP_TILE_ELEMS];
	const uint n0 = tgid.x * MPP_BN;
	const uint m0 = tgid.y * MPP_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;
	const float gs = (p.has_global_scale != 0u) ? g_scale[0] : 1.0f;
	const MetalMppFp4Tile bl{W, scales, gs, n0, min(MPP_BN, p.R - n0), p.K,
				 p.w_row_bytes, p.s_row_bytes, p.is_mxfp4};
	metal_mpp_gemm_store<half>(sh_A, sh_B, X, m0, p.n_tokens, p.K, bl, Y, bias, p.has_bias,
				   n0, p.R, tid);
}

kernel void moe_grouped_gate_up_swiglu_fp4_mpp(
		device const float                 *sorted_x   [[buffer(0)]],
		device const uchar                 *gate_w     [[buffer(1)]],
		device const uchar                 *gate_s     [[buffer(2)]],
		device const float                 *gate_gs    [[buffer(3)]],
		device const uchar                 *up_w       [[buffer(4)]],
		device const uchar                 *up_s       [[buffer(5)]],
		device const float                 *up_gs      [[buffer(6)]],
		device const MetalMoeTileDesc      *tile_map   [[buffer(7)]],
		device float                       *sorted_act [[buffer(8)]],
		constant MetalMoeGroupedFp4Params  &p          [[buffer(9)]],
		uint2 tgid                                      [[threadgroup_position_in_grid]],
		uint  tid                                       [[thread_index_in_threadgroup]])
{
	threadgroup half sh_A[MPP_TILE_ELEMS];
	threadgroup half sh_Bg[MPP_TILE_ELEMS];
	threadgroup half sh_Bu[MPP_TILE_ELEMS];
	const uint n0 = tgid.x * MPP_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	const uint n_valid = min(MPP_BN, p.R - n0);
	const uint ur0     = (p.fused_gate_up != 0u) ? (p.R + n0) : n0;
	const float g_gs = (p.g_has_global_scale != 0u)
			   ? gate_gs[ulong(td.local_exp) * ulong(p.g_gscale_stride_elems)]
			   : 1.0f;
	const float u_gs = (p.u_has_global_scale != 0u)
			   ? up_gs[ulong(td.local_exp) * ulong(p.u_gscale_stride_elems)]
			   : 1.0f;
	const MetalMppFp4Tile gate{
		gate_w + ulong(td.local_exp) * p.g_w_stride,
		gate_s + ulong(td.local_exp) * p.g_s_stride,
		g_gs, n0, n_valid, p.K,
		p.g_w_row_bytes, p.g_s_row_bytes, p.g_is_mxfp4};
	const MetalMppFp4Tile up{
		up_w + ulong(td.local_exp) * p.u_w_stride,
		up_s + ulong(td.local_exp) * p.u_s_stride,
		u_gs, ur0, n_valid, p.K,
		p.u_w_row_bytes, p.u_s_row_bytes, p.u_is_mxfp4};
	metal_mpp_gemm_swiglu_store<half>(sh_A, sh_Bg, sh_Bu,
					  sorted_x + ulong(td.m_start) * ulong(p.K),
					  0u, td.m_len, p.K, gate, up,
					  sorted_act + ulong(td.m_start) * ulong(p.R), n0, p.R, tid);
}

kernel void moe_grouped_down_fp4_mpp(
		device const float                 *sorted_act [[buffer(0)]],
		device const uchar                 *down_w     [[buffer(1)]],
		device const uchar                 *down_s     [[buffer(2)]],
		device const float                 *down_gs    [[buffer(3)]],
		device const MetalMoeTileDesc      *tile_map   [[buffer(4)]],
		device float                       *sorted_out [[buffer(5)]],
		constant MetalMoeGroupedFp4Params  &p          [[buffer(6)]],
		uint2 tgid                                      [[threadgroup_position_in_grid]],
		uint  tid                                       [[thread_index_in_threadgroup]])
{
	threadgroup half sh_A[MPP_TILE_ELEMS];
	threadgroup half sh_B[MPP_TILE_ELEMS];
	const uint n0 = tgid.x * MPP_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	device float *Yt = sorted_out + ulong(td.m_start) * ulong(p.R);
	const float d_gs = (p.g_has_global_scale != 0u)
			   ? down_gs[ulong(td.local_exp) * ulong(p.g_gscale_stride_elems)]
			   : 1.0f;
	const MetalMppFp4Tile bl{
		down_w + ulong(td.local_exp) * p.g_w_stride,
		down_s + ulong(td.local_exp) * p.g_s_stride,
		d_gs, n0, min(MPP_BN, p.R - n0), p.K,
		p.g_w_row_bytes, p.g_s_row_bytes, p.g_is_mxfp4};
	metal_mpp_gemm_store<half>(sh_A, sh_B, sorted_act + ulong(td.m_start) * ulong(p.K),
				   0u, td.m_len, p.K, bl, Yt, Yt, 0u, n0, p.R, tid);
}

#endif /* CINDER_ENGINE_METAL4_QUANT_FP4_METAL */
