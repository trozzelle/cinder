/*
 * Cinder: engine/kernels/metal4_quant_awq_gptq.metal
 *
 * Metal 4 MetalPerformancePrimitives matmul2d kernels for WeightFormat::AwqGptq
 * (AutoAWQ gemm/gemv and AutoGPTQ/GPTQModel 4-bit & 8-bit):
 *   matmul_awq_gptq_mpp                       dense
 *   moe_grouped_gate_up_swiglu_awq_gptq_mpp   token-grouped MoE gate/up (separate or fused)
 *   moe_grouped_down_awq_gptq_mpp             token-grouped MoE down
 *
 * Reuses awq_gptq_load_b_tile from quant_awq_gptq.metal (CINDER_METAL4_COMPANION
 * exposes only the constants and tile loader) and metal_mpp_gemm_* from
 * metal4_mpp.metal. Buffer bindings match the _mma kernels of the Metal 3.1
 * library; tiles are [64 tokens x 64 rows] instead of [32 x 64].
 */
#ifndef CINDER_ENGINE_METAL4_QUANT_AWQ_GPTQ_METAL
#define CINDER_ENGINE_METAL4_QUANT_AWQ_GPTQ_METAL

#include "metal/quant/quant_awq_gptq.metal"

struct MetalMppAwqGptqTile {
	device const uint  *qweight;
	device const uchar *scales;
	device const uint  *qzeros;
	device const int   *g_idx;
	uint                row_first;
	uint                n_valid;
	uint                K;
	uint                mat_R;
	uint                kind;
	uint                bits;
	uint                group_size;
	uint                n_groups;
	uint                scale_dtype;
	uint                has_qzeros;
	uint                zero_plus_one;
	uint                has_g_idx;

	void load(threadgroup half *sh_B, uint k0, uint tid) thread const
	{
		awq_gptq_load_b_tile<half, MPP_LD>(sh_B, qweight, scales, qzeros, g_idx,
						   row_first, n_valid, k0, K, mat_R, kind, bits,
						   group_size, n_groups, scale_dtype,
						   has_qzeros, zero_plus_one, has_g_idx, tid);
	}
};

kernel void matmul_awq_gptq_mpp(device const float                *X       [[buffer(0)]],
				device const uint                 *qweight [[buffer(1)]],
				device const uchar                *scales  [[buffer(2)]],
				device const uint                 *qzeros  [[buffer(3)]],
				device const int                  *g_idx   [[buffer(4)]],
				device const float                *bias    [[buffer(5)]],
				device float                      *Y       [[buffer(6)]],
				constant MetalAwqGptqMatmulParams &p       [[buffer(7)]],
				uint2 tgid                                 [[threadgroup_position_in_grid]],
				uint  tid                                  [[thread_index_in_threadgroup]])
{
	threadgroup half sh_A[MPP_TILE_ELEMS];
	threadgroup half sh_B[MPP_TILE_ELEMS];
	const uint n0 = tgid.x * MPP_BN;
	const uint m0 = tgid.y * MPP_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;
	const MetalMppAwqGptqTile bl{qweight, scales, qzeros, g_idx, n0, min(MPP_BN, p.R - n0),
				     p.K, p.R, p.kind, p.bits, p.group_size, p.n_groups,
				     p.scale_dtype, p.has_qzeros, p.zero_plus_one, p.has_g_idx};
	metal_mpp_gemm_store<half>(sh_A, sh_B, X, m0, p.n_tokens, p.K, bl, Y, bias, p.has_bias,
				   n0, p.R, tid);
}

kernel void moe_grouped_gate_up_swiglu_awq_gptq_mpp(
		device const float                    *sorted_x   [[buffer(0)]],
		device const uint                     *gate_qw    [[buffer(1)]],
		device const uchar                    *gate_s     [[buffer(2)]],
		device const uint                     *gate_qz    [[buffer(3)]],
		device const int                      *gate_gi    [[buffer(4)]],
		device const uint                     *up_qw      [[buffer(5)]],
		device const uchar                    *up_s       [[buffer(6)]],
		device const uint                     *up_qz      [[buffer(7)]],
		device const int                      *up_gi      [[buffer(8)]],
		device const MetalMoeTileDesc         *tile_map   [[buffer(9)]],
		device float                          *sorted_act [[buffer(10)]],
		constant MetalMoeGroupedAwqGptqParams &p          [[buffer(11)]],
		uint2 tgid                                        [[threadgroup_position_in_grid]],
		uint  tid                                         [[thread_index_in_threadgroup]])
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

	const MetalMppAwqGptqTile gate{
		(device const uint *)((device const uchar *)gate_qw + ulong(td.local_exp) * p.g_w_stride),
		gate_s + ulong(td.local_exp) * p.g_s_stride,
		(device const uint *)((device const uchar *)gate_qz + ulong(td.local_exp) * p.g_qz_stride),
		(device const int *)((device const uchar *)gate_gi + ulong(td.local_exp) * p.g_gi_stride),
		n0, n_valid, p.K, p.g_R, p.g_kind, p.g_bits, p.g_group_size, p.g_n_groups,
		p.g_scale_dtype, p.g_has_qzeros, p.g_zero_plus_one, p.g_has_g_idx};
	const MetalMppAwqGptqTile up{
		(device const uint *)((device const uchar *)up_qw + ulong(td.local_exp) * p.u_w_stride),
		up_s + ulong(td.local_exp) * p.u_s_stride,
		(device const uint *)((device const uchar *)up_qz + ulong(td.local_exp) * p.u_qz_stride),
		(device const int *)((device const uchar *)up_gi + ulong(td.local_exp) * p.u_gi_stride),
		ur0, n_valid, p.K, p.u_R, p.u_kind, p.u_bits, p.u_group_size, p.u_n_groups,
		p.u_scale_dtype, p.u_has_qzeros, p.u_zero_plus_one, p.u_has_g_idx};
	metal_mpp_gemm_swiglu_store<half>(sh_A, sh_Bg, sh_Bu,
					  sorted_x + ulong(td.m_start) * ulong(p.K),
					  0u, td.m_len, p.K, gate, up,
					  sorted_act + ulong(td.m_start) * ulong(p.R), n0, p.R, tid);
}

kernel void moe_grouped_down_awq_gptq_mpp(
		device const float                    *sorted_act [[buffer(0)]],
		device const uint                     *down_qw    [[buffer(1)]],
		device const uchar                    *down_s     [[buffer(2)]],
		device const uint                     *down_qz    [[buffer(3)]],
		device const int                      *down_gi    [[buffer(4)]],
		device const MetalMoeTileDesc         *tile_map   [[buffer(5)]],
		device float                          *sorted_out [[buffer(6)]],
		constant MetalMoeGroupedAwqGptqParams &p          [[buffer(7)]],
		uint2 tgid                                        [[threadgroup_position_in_grid]],
		uint  tid                                         [[thread_index_in_threadgroup]])
{
	threadgroup half sh_A[MPP_TILE_ELEMS];
	threadgroup half sh_B[MPP_TILE_ELEMS];
	const uint n0 = tgid.x * MPP_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	device float *Yt = sorted_out + ulong(td.m_start) * ulong(p.R);
	const MetalMppAwqGptqTile bl{
		(device const uint *)((device const uchar *)down_qw + ulong(td.local_exp) * p.g_w_stride),
		down_s + ulong(td.local_exp) * p.g_s_stride,
		(device const uint *)((device const uchar *)down_qz + ulong(td.local_exp) * p.g_qz_stride),
		(device const int *)((device const uchar *)down_gi + ulong(td.local_exp) * p.g_gi_stride),
		n0, min(MPP_BN, p.R - n0), p.K, p.g_R, p.g_kind, p.g_bits, p.g_group_size,
		p.g_n_groups, p.g_scale_dtype, p.g_has_qzeros, p.g_zero_plus_one, p.g_has_g_idx};
	metal_mpp_gemm_store<half>(sh_A, sh_B, sorted_act + ulong(td.m_start) * ulong(p.K),
				   0u, td.m_len, p.K, bl, Yt, Yt, 0u, n0, p.R, tid);
}

#endif /* CINDER_ENGINE_METAL4_QUANT_AWQ_GPTQ_METAL */
