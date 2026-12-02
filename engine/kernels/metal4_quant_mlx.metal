/*
 * Cinder: engine/kernels/metal4_quant_mlx.metal
 *
 * Metal 4 MetalPerformancePrimitives matmul2d kernels for the 6 MLX Affine variants
 * (Q4 / Q8 x group size 32 / 64 / 128, F32 / F16 / BF16 scale and bias planes):
 *   matmul_mlx_{q4,q8}_g{32,64,128}_mpp                        dense
 *   moe_grouped_gate_up_swiglu_mlx_{q4,q8}_g{32,64,128}_mpp    token-grouped MoE gate/up
 *   moe_grouped_down_mlx_{q4,q8}_g{32,64,128}_mpp              token-grouped MoE down
 *
 * The 3-plane weight tile loader is the one in quant_mlx.metal (mlx_load_b_tile); with
 * CINDER_METAL4_COMPANION defined by metal4_ops.metal only that loader is compiled
 * from quant_mlx.metal. The matrix-core mechanics live in metal4_mpp.metal. Buffer
 * bindings match the _mma kernels of the Metal 3.1 library; tiles are
 * [64 tokens x 64 rows] instead of [32 x 64].
 */
#ifndef CINDER_ENGINE_METAL4_QUANT_MLX_METAL
#define CINDER_ENGINE_METAL4_QUANT_MLX_METAL

#include "quant_mlx.metal"

/* B-operand provider for metal_mpp_gemm_store: 64 rows of one MLX affine weight matrix / expert slab. */
template <uint G, bool IS_Q8, typename T>
struct MetalMppMlxTile {
	device const uint  *W_u32;      /* row 0 of the tile */
	device const uchar *scales;
	device const uchar *biases;
	uint                w_row_words;
	uint                s_row_bytes;
	uint                b_row_bytes;
	uint                scale_dtype;
	uint                bias_dtype;
	uint                n_valid;    /* rows of the tile that exist: 1 .. 64 */

	void load(threadgroup T *sh_B, uint k0, uint tid) thread const
	{
		mlx_load_b_tile<G, IS_Q8, T, MPP_LD>(sh_B, W_u32, scales, biases,
						     w_row_words, s_row_bytes, b_row_bytes,
						     scale_dtype, bias_dtype, n_valid, k0, tid);
	}
};

template <uint G, bool IS_Q8, typename T>
inline void matmul_mlx_mpp_impl(device const float       *X,
				device const uint        *W_u32,
				device const uchar       *scales,
				device const uchar       *biases,
				device const float       *bias,
				device float             *Y,
				constant MlxMatmulParams &p,
				threadgroup T            *sh_A,
				threadgroup T            *sh_B,
				uint2                     tgid,
				uint                      tid)
{
	const uint n0 = tgid.x * MPP_BN;
	const uint m0 = tgid.y * MPP_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;
	const MetalMppMlxTile<G, IS_Q8, T> bl{
		W_u32  + ulong(n0) * ulong(p.w_row_words),
		scales + ulong(n0) * ulong(p.s_row_bytes),
		biases + ulong(n0) * ulong(p.b_row_bytes),
		p.w_row_words, p.s_row_bytes, p.b_row_bytes, p.scale_dtype, p.bias_dtype,
		min(MPP_BN, p.R - n0)};
	metal_mpp_gemm_store<T>(sh_A, sh_B, X, m0, p.n_tokens, p.K, bl, Y, bias, p.has_bias,
				n0, p.R, tid);
}

#define DEFINE_MATMUL_MLX_MPP_KERNEL(NAME, G, IS_Q8)                                         \
kernel void NAME(device const float       *X      [[buffer(0)]],                             \
		 device const uint        *W_u32  [[buffer(1)]],                             \
		 device const uchar       *scales [[buffer(2)]],                             \
		 device const uchar       *biases [[buffer(3)]],                             \
		 device const float       *bias   [[buffer(4)]],                             \
		 device float             *Y      [[buffer(5)]],                             \
		 constant MlxMatmulParams &p      [[buffer(6)]],                             \
		 uint2 tgid                       [[threadgroup_position_in_grid]],          \
		 uint  tid                        [[thread_index_in_threadgroup]])           \
{                                                                                            \
	threadgroup half sh_A[MPP_TILE_ELEMS];                                               \
	threadgroup half sh_B[MPP_TILE_ELEMS];                                               \
	matmul_mlx_mpp_impl<G, IS_Q8, half>(X, W_u32, scales, biases, bias, Y, p,            \
					    sh_A, sh_B, tgid, tid);                          \
}

DEFINE_MATMUL_MLX_MPP_KERNEL(matmul_mlx_q4_g32_mpp,  32u,  false)
DEFINE_MATMUL_MLX_MPP_KERNEL(matmul_mlx_q4_g64_mpp,  64u,  false)
DEFINE_MATMUL_MLX_MPP_KERNEL(matmul_mlx_q4_g128_mpp, 128u, false)
DEFINE_MATMUL_MLX_MPP_KERNEL(matmul_mlx_q8_g32_mpp,  32u,  true)
DEFINE_MATMUL_MLX_MPP_KERNEL(matmul_mlx_q8_g64_mpp,  64u,  true)
DEFINE_MATMUL_MLX_MPP_KERNEL(matmul_mlx_q8_g128_mpp, 128u, true)

/*
 * Token-grouped MoE GEMMs (indirect dispatch, one tile of <= 64 rows of one local
 * expert per threadgroup). The down weight rides in the gate_* fields of
 * MetalMoeGroupedMlxParams.
 */
template <uint G, bool IS_Q8, typename T>
inline void moe_grouped_gate_up_mlx_mpp_impl(device const float                *sorted_x,
					     device const uint                 *gate_w,
					     device const uchar                *gate_s,
					     device const uchar                *gate_b,
					     device const uint                 *up_w,
					     device const uchar                *up_s,
					     device const uchar                *up_b,
					     device const MetalMoeTileDesc     *tile_map,
					     device float                      *sorted_act,
					     constant MetalMoeGroupedMlxParams &p,
					     threadgroup T                     *sh_A,
					     threadgroup T                     *sh_Bg,
					     threadgroup T                     *sh_Bu,
					     uint2                              tgid,
					     uint                               tid)
{
	const uint n0 = tgid.x * MPP_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	const uint n_valid = min(MPP_BN, p.R - n0);
	const uint ur0     = p.up_row_offset + n0;
	const MetalMppMlxTile<G, IS_Q8, T> gate{
		gate_w + ulong(td.local_exp) * p.gate_w_exp_words + ulong(n0) * ulong(p.gate_w_row_words),
		gate_s + ulong(td.local_exp) * p.gate_s_exp_bytes + ulong(n0) * ulong(p.gate_s_row_bytes),
		gate_b + ulong(td.local_exp) * p.gate_b_exp_bytes + ulong(n0) * ulong(p.gate_b_row_bytes),
		p.gate_w_row_words, p.gate_s_row_bytes, p.gate_b_row_bytes,
		p.gate_scale_dtype, p.gate_bias_dtype, n_valid};
	const MetalMppMlxTile<G, IS_Q8, T> up{
		up_w + ulong(td.local_exp) * p.up_w_exp_words + ulong(ur0) * ulong(p.up_w_row_words),
		up_s + ulong(td.local_exp) * p.up_s_exp_bytes + ulong(ur0) * ulong(p.up_s_row_bytes),
		up_b + ulong(td.local_exp) * p.up_b_exp_bytes + ulong(ur0) * ulong(p.up_b_row_bytes),
		p.up_w_row_words, p.up_s_row_bytes, p.up_b_row_bytes,
		p.up_scale_dtype, p.up_bias_dtype, n_valid};
	metal_mpp_gemm_swiglu_store<T>(sh_A, sh_Bg, sh_Bu,
				       sorted_x + ulong(td.m_start) * ulong(p.K),
				       0u, td.m_len, p.K, gate, up,
				       sorted_act + ulong(td.m_start) * ulong(p.R), n0, p.R, tid);
}

template <uint G, bool IS_Q8, typename T>
inline void moe_grouped_down_mlx_mpp_impl(device const float                *sorted_act,
					  device const uint                 *down_w,
					  device const uchar                *down_s,
					  device const uchar                *down_b,
					  device const MetalMoeTileDesc     *tile_map,
					  device float                      *sorted_out,
					  constant MetalMoeGroupedMlxParams &p,
					  threadgroup T                     *sh_A,
					  threadgroup T                     *sh_B,
					  uint2                              tgid,
					  uint                               tid)
{
	const uint n0 = tgid.x * MPP_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	device float *Yt = sorted_out + ulong(td.m_start) * ulong(p.R);
	const MetalMppMlxTile<G, IS_Q8, T> bl{
		down_w + ulong(td.local_exp) * p.gate_w_exp_words + ulong(n0) * ulong(p.gate_w_row_words),
		down_s + ulong(td.local_exp) * p.gate_s_exp_bytes + ulong(n0) * ulong(p.gate_s_row_bytes),
		down_b + ulong(td.local_exp) * p.gate_b_exp_bytes + ulong(n0) * ulong(p.gate_b_row_bytes),
		p.gate_w_row_words, p.gate_s_row_bytes, p.gate_b_row_bytes,
		p.gate_scale_dtype, p.gate_bias_dtype, min(MPP_BN, p.R - n0)};
	metal_mpp_gemm_store<T>(sh_A, sh_B, sorted_act + ulong(td.m_start) * ulong(p.K),
				0u, td.m_len, p.K, bl, Yt, Yt, 0u, n0, p.R, tid);
}

#define DEFINE_MOE_GROUPED_MLX_MPP_KERNELS(SUFFIX, G, IS_Q8)                                        \
kernel void moe_grouped_gate_up_swiglu_mlx_##SUFFIX##_mpp(                                         \
		device const float                 *sorted_x   [[buffer(0)]],                      \
		device const uint                  *gate_w     [[buffer(1)]],                      \
		device const uchar                 *gate_s     [[buffer(2)]],                      \
		device const uchar                 *gate_b     [[buffer(3)]],                      \
		device const uint                  *up_w       [[buffer(4)]],                      \
		device const uchar                 *up_s       [[buffer(5)]],                      \
		device const uchar                 *up_b       [[buffer(6)]],                      \
		device const MetalMoeTileDesc      *tile_map   [[buffer(7)]],                      \
		device float                       *sorted_act [[buffer(8)]],                      \
		constant MetalMoeGroupedMlxParams  &p          [[buffer(9)]],                      \
		uint2 tgid                                      [[threadgroup_position_in_grid]],  \
		uint  tid                                       [[thread_index_in_threadgroup]])   \
{                                                                                                   \
	threadgroup half sh_A[MPP_TILE_ELEMS];                                                      \
	threadgroup half sh_Bg[MPP_TILE_ELEMS];                                                     \
	threadgroup half sh_Bu[MPP_TILE_ELEMS];                                                     \
	moe_grouped_gate_up_mlx_mpp_impl<G, IS_Q8, half>(sorted_x, gate_w, gate_s, gate_b,          \
							 up_w, up_s, up_b, tile_map, sorted_act,    \
							 p, sh_A, sh_Bg, sh_Bu, tgid, tid);         \
}                                                                                                   \
kernel void moe_grouped_down_mlx_##SUFFIX##_mpp(                                                   \
		device const float                 *sorted_act [[buffer(0)]],                      \
		device const uint                  *down_w     [[buffer(1)]],                      \
		device const uchar                 *down_s     [[buffer(2)]],                      \
		device const uchar                 *down_b     [[buffer(3)]],                      \
		device const MetalMoeTileDesc      *tile_map   [[buffer(4)]],                      \
		device float                       *sorted_out [[buffer(5)]],                      \
		constant MetalMoeGroupedMlxParams  &p          [[buffer(6)]],                      \
		uint2 tgid                                      [[threadgroup_position_in_grid]],  \
		uint  tid                                       [[thread_index_in_threadgroup]])   \
{                                                                                                   \
	threadgroup half sh_A[MPP_TILE_ELEMS];                                                      \
	threadgroup half sh_B[MPP_TILE_ELEMS];                                                      \
	moe_grouped_down_mlx_mpp_impl<G, IS_Q8, half>(sorted_act, down_w, down_s, down_b,           \
						      tile_map, sorted_out, p, sh_A, sh_B,          \
						      tgid, tid);                                   \
}

DEFINE_MOE_GROUPED_MLX_MPP_KERNELS(q4_g32,  32u,  false)
DEFINE_MOE_GROUPED_MLX_MPP_KERNELS(q4_g64,  64u,  false)
DEFINE_MOE_GROUPED_MLX_MPP_KERNELS(q4_g128, 128u, false)
DEFINE_MOE_GROUPED_MLX_MPP_KERNELS(q8_g32,  32u,  true)
DEFINE_MOE_GROUPED_MLX_MPP_KERNELS(q8_g64,  64u,  true)
DEFINE_MOE_GROUPED_MLX_MPP_KERNELS(q8_g128, 128u, true)

#endif /* CINDER_ENGINE_METAL4_QUANT_MLX_METAL */
