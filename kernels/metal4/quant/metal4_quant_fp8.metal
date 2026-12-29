/*
 * Cinder: engine/kernels/metal4_quant_fp8.metal
 *
 * Metal 4 MetalPerformancePrimitives matmul2d kernels for the 2-plane FP8 E4M3FN
 * Fp8Block2D format (InputVec / OutputVec / Tiled2D scales, arbitrary tile_r / tile_k /
 * tile_row_phase, odd K tails):
 *   matmul_fp8_mpp                       dense
 *   moe_grouped_gate_up_swiglu_fp8_mpp   token-grouped MoE gate/up (separate or fused)
 *   moe_grouped_down_fp8_mpp             token-grouped MoE down
 *
 * The weight tile loader is the one in quant_fp8.metal (fp8_load_b_tile), which decodes
 * fp8_e4m3fn_to_f32(w) * scale into the half tile for every scale layout; with
 * CINDER_METAL4_COMPANION defined by metal4_ops.metal only that loader (and the scale
 * helpers it needs) is compiled from quant_fp8.metal. The matrix-core mechanics live in
 * metal4_mpp.metal. Buffer bindings match the _mma kernels of the Metal 3.1 library;
 * tiles are [64 tokens x 64 rows] instead of [32 x 64].
 */
#ifndef CINDER_ENGINE_METAL4_QUANT_FP8_METAL
#define CINDER_ENGINE_METAL4_QUANT_FP8_METAL

#include "metal/quant/quant_fp8.metal"

/* B-operand provider for metal_mpp_gemm_store: 64 rows of one FP8 weight matrix / expert slab. */
struct MetalMppFp8Tile {
	device const uchar *W;               /* matrix / expert slab base */
	device const uchar *scales;          /* matching scale slab base */
	uint                row_first;       /* logical row of tile row 0 */
	uint                n_valid;         /* rows of the tile that exist: 1 .. 64 */
	uint                K;
	uint                scale_dtype;
	uint                scale_layout;
	uint                tile_r;
	uint                tile_k;
	uint                scale_row_elems;
	uint                tile_row_phase;

	void load(threadgroup half *sh_B, uint k0, uint tid) thread const
	{
		fp8_load_b_tile<half, MPP_LD>(sh_B, W, scales, row_first, n_valid, k0, K,
					      scale_dtype, scale_layout, tile_r, tile_k,
					      scale_row_elems, tile_row_phase, tid);
	}
};

kernel void matmul_fp8_mpp(device const float           *X      [[buffer(0)]],
			   device const uchar           *W      [[buffer(1)]],
			   device const uchar           *scales [[buffer(2)]],
			   device const float           *bias   [[buffer(3)]],
			   device float                 *Y      [[buffer(4)]],
			   constant MetalFp8MatmulParams &p     [[buffer(5)]],
			   uint2 tgid                           [[threadgroup_position_in_grid]],
			   uint  tid                            [[thread_index_in_threadgroup]])
{
	threadgroup half sh_A[MPP_TILE_ELEMS];
	threadgroup half sh_B[MPP_TILE_ELEMS];
	const uint n0 = tgid.x * MPP_BN;
	const uint m0 = tgid.y * MPP_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;
	const MetalMppFp8Tile bl{W, scales, n0, min(MPP_BN, p.R - n0), p.K,
				 p.scale_dtype, p.scale_layout, p.tile_r, p.tile_k,
				 p.scale_row_elems, p.tile_row_phase};
	metal_mpp_gemm_store<half>(sh_A, sh_B, X, m0, p.n_tokens, p.K, bl, Y, bias, p.has_bias,
				   n0, p.R, tid);
}

/*
 * Token-grouped MoE GEMMs (indirect dispatch, one tile of <= 64 rows of one local
 * expert per threadgroup). The down weight rides in the g_* fields of
 * MetalMoeGroupedFp8Params; expert scale tiles never carry a tile_row_phase.
 */
kernel void moe_grouped_gate_up_swiglu_fp8_mpp(
		device const float                 *sorted_x   [[buffer(0)]],
		device const uchar                 *gate_w     [[buffer(1)]],
		device const uchar                 *gate_s     [[buffer(2)]],
		device const uchar                 *up_w       [[buffer(3)]],
		device const uchar                 *up_s       [[buffer(4)]],
		device const MetalMoeTileDesc      *tile_map   [[buffer(5)]],
		device float                       *sorted_act [[buffer(6)]],
		constant MetalMoeGroupedFp8Params  &p          [[buffer(7)]],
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
	const MetalMppFp8Tile gate{
		gate_w + ulong(td.local_exp) * p.g_w_stride,
		gate_s + ulong(td.local_exp) * p.g_s_stride,
		n0, n_valid, p.K,
		p.g_scale_dtype, p.g_scale_layout, p.g_tile_r, p.g_tile_k, p.g_scale_row_elems, 0u};
	const MetalMppFp8Tile up{
		up_w + ulong(td.local_exp) * p.u_w_stride,
		up_s + ulong(td.local_exp) * p.u_s_stride,
		ur0, n_valid, p.K,
		p.u_scale_dtype, p.u_scale_layout, p.u_tile_r, p.u_tile_k, p.u_scale_row_elems, 0u};
	metal_mpp_gemm_swiglu_store<half>(sh_A, sh_Bg, sh_Bu,
					  sorted_x + ulong(td.m_start) * ulong(p.K),
					  0u, td.m_len, p.K, gate, up,
					  sorted_act + ulong(td.m_start) * ulong(p.R), n0, p.R, tid);
}

kernel void moe_grouped_down_fp8_mpp(
		device const float                 *sorted_act [[buffer(0)]],
		device const uchar                 *down_w     [[buffer(1)]],
		device const uchar                 *down_s     [[buffer(2)]],
		device const MetalMoeTileDesc      *tile_map   [[buffer(3)]],
		device float                       *sorted_out [[buffer(4)]],
		constant MetalMoeGroupedFp8Params  &p          [[buffer(5)]],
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
	const MetalMppFp8Tile bl{
		down_w + ulong(td.local_exp) * p.g_w_stride,
		down_s + ulong(td.local_exp) * p.g_s_stride,
		n0, min(MPP_BN, p.R - n0), p.K,
		p.g_scale_dtype, p.g_scale_layout, p.g_tile_r, p.g_tile_k, p.g_scale_row_elems, 0u};
	metal_mpp_gemm_store<half>(sh_A, sh_B, sorted_act + ulong(td.m_start) * ulong(p.K),
				   0u, td.m_len, p.K, bl, Yt, Yt, 0u, n0, p.R, tid);
}

#endif /* CINDER_ENGINE_METAL4_QUANT_FP8_METAL */
