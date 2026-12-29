/*
 * Cinder: engine/kernels/metal4_quant_ggml.metal
 *
 * Metal 4 MetalPerformancePrimitives matmul2d kernels for all 26 GGML block types
 * (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
 * IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, TQ1_0, TQ2_0,
 * MXFP4, NVFP4) with optional 2-plane global scale:
 *   matmul_<type>_mpp                          dense  Y = X . W^T * gs (+ bias)
 *   moe_grouped_gate_up_swiglu_<type>_mpp      token-grouped MoE gate/up + SwiGLU
 *   moe_grouped_down_<type>_mpp                token-grouped MoE down projection
 *   moe_grouped_gate_up_situ_<type>_mpp        token-grouped Inkling 2 SiTU
 * The weight tile loader is the one in quant_ggml.metal (ggml_load_b_tile); with
 * CINDER_METAL4_COMPANION defined by metal4_ops.metal only that loader is compiled
 * from quant_ggml.metal, so no decode logic is duplicated and no scalar kernels leak
 * into the Metal 4 library. The matrix-core mechanics live in metal4_mpp.metal.
 * Buffer bindings match the _mma kernels of the Metal 3.1 library; tiles are
 * [64 tokens x 64 rows] instead of [32 x 64].
 */
#ifndef CINDER_ENGINE_METAL4_QUANT_GGML_METAL
#define CINDER_ENGINE_METAL4_QUANT_GGML_METAL

#include "metal/quant/quant_ggml.metal"

/* B-operand provider for metal_mpp_gemm_store: 64 rows of one GGML weight matrix / expert slab. */
template <uint QTYPE, typename T>
struct MetalMppGgmlTile {
	device const uchar *W;       /* row 0 of the tile */
	uint                row_bytes;
	uint                n_valid; /* rows of the tile that exist: 1 .. 64 */
	uint                K;

	void load(threadgroup T *sh_B, uint k0, uint tid) thread const
	{
		ggml_load_b_tile<QTYPE, T, MPP_LD>(sh_B, W, row_bytes, n_valid, k0, K, tid);
	}
};

template <uint QTYPE, typename T>
inline void matmul_ggml_mpp_impl(device const float    *X,
				 device const uchar    *W,
				 device const float    *bias,
				 device float          *Y,
				 constant MatmulParams &p,
				 device const float    *w_scale,
				 threadgroup T         *sh_A,
				 threadgroup T         *sh_B,
				 uint2                  tgid,
				 uint                   tid)
{
	const uint n0 = tgid.x * MPP_BN;
	const uint m0 = tgid.y * MPP_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	const MetalMppGgmlTile<QTYPE, T> bl{W + ulong(n0) * ulong(p.row_bytes), p.row_bytes,
					    min(MPP_BN, p.R - n0), p.K};
	metal_mpp_gemm_store<T>(sh_A, sh_B, X, m0, p.n_tokens, p.K, bl, Y, bias, p.has_bias,
				n0, p.R, tid, gs);
}

#define DEFINE_MATMUL_GGML_MPP_KERNEL(NAME, QTYPE, T)                                       \
kernel void NAME(device const float    *X       [[buffer(0)]],                              \
		 device const uchar    *W       [[buffer(1)]],                              \
		 device const float    *bias    [[buffer(2)]],                              \
		 device float          *Y       [[buffer(3)]],                              \
		 constant MatmulParams &p       [[buffer(4)]],                              \
		 device const float    *w_scale [[buffer(5)]],                              \
		 uint2 tgid                     [[threadgroup_position_in_grid]],           \
		 uint  tid                      [[thread_index_in_threadgroup]])            \
{                                                                                           \
	threadgroup T sh_A[MPP_TILE_ELEMS];                                                 \
	threadgroup T sh_B[MPP_TILE_ELEMS];                                                 \
	matmul_ggml_mpp_impl<QTYPE, T>(X, W, bias, Y, p, w_scale, sh_A, sh_B, tgid, tid);   \
}

DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_f32_mpp,     GGML_F32,     half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_f16_mpp,     GGML_F16,     half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_bf16_mpp,    GGML_BF16,    bfloat)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_q4_0_mpp,    GGML_Q4_0,    half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_q4_1_mpp,    GGML_Q4_1,    half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_q5_0_mpp,    GGML_Q5_0,    half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_q5_1_mpp,    GGML_Q5_1,    half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_q8_0_mpp,    GGML_Q8_0,    half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_q4_k_mpp,    GGML_Q4_K,    half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_q5_k_mpp,    GGML_Q5_K,    half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_q6_k_mpp,    GGML_Q6_K,    half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_iq4_nl_mpp,  GGML_IQ4_NL,  half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_mxfp4_mpp,   GGML_MXFP4,   half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_nvfp4_mpp,   GGML_NVFP4,   half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_q2_k_mpp,    GGML_Q2_K,    half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_q3_k_mpp,    GGML_Q3_K,    half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_iq2_xxs_mpp, GGML_IQ2_XXS, half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_iq2_xs_mpp,  GGML_IQ2_XS,  half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_iq3_xxs_mpp, GGML_IQ3_XXS, half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_iq1_s_mpp,   GGML_IQ1_S,   half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_iq3_s_mpp,   GGML_IQ3_S,   half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_iq2_s_mpp,   GGML_IQ2_S,   half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_iq4_xs_mpp,  GGML_IQ4_XS,  half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_iq1_m_mpp,   GGML_IQ1_M,   half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_tq1_0_mpp,   GGML_TQ1_0,   half)
DEFINE_MATMUL_GGML_MPP_KERNEL(matmul_tq2_0_mpp,   GGML_TQ2_0,   half)
/*
 * Token-grouped MoE GEMMs (indirect dispatch, one tile of <= 64 rows of one local
 * expert per threadgroup). The down weight rides in the gate_* fields of
 * MetalMoeGroupedGgmlParams.
 */
template <uint QTYPE, typename T>
inline void moe_grouped_gate_up_ggml_mpp_impl(device const float                 *sorted_x,
					      device const uchar                 *gate_w,
					      device const uchar                 *up_w,
					      device const MetalMoeTileDesc      *tile_map,
					      device float                       *sorted_act,
					      constant MetalMoeGroupedGgmlParams &p,
					      device const float                 *g_scale,
					      device const float                 *u_scale,
					      threadgroup T                      *sh_A,
					      threadgroup T                      *sh_Bg,
					      threadgroup T                      *sh_Bu,
					      uint2                               tgid,
					      uint                                tid)
{
	const uint n0 = tgid.x * MPP_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	const uint n_valid = min(MPP_BN, p.R - n0);
	const MetalMppGgmlTile<QTYPE, T> gate{
		gate_w + ulong(td.local_exp) * p.gate_exp_stride + ulong(n0) * ulong(p.gate_row_bytes),
		p.gate_row_bytes, n_valid, p.K};
	const MetalMppGgmlTile<QTYPE, T> up{
		up_w + p.up_base_offset + ulong(td.local_exp) * p.up_exp_stride +
			ulong(n0) * ulong(p.up_row_bytes),
		p.up_row_bytes, n_valid, p.K};
	const float gs = (p.g_has_scale != 0u) ? g_scale[td.local_exp * p.g_scale_stride_elems] : 1.0f;
	const float us = (p.u_has_scale != 0u) ? u_scale[td.local_exp * p.u_scale_stride_elems] : 1.0f;
	metal_mpp_gemm_swiglu_store<T>(sh_A, sh_Bg, sh_Bu,
				       sorted_x + ulong(td.m_start) * ulong(p.K),
				       0u, td.m_len, p.K, gate, up,
				       sorted_act + ulong(td.m_start) * ulong(p.R), n0, p.R, tid,
				       gs, us);
}

template <uint QTYPE, typename T>
inline void moe_grouped_down_ggml_mpp_impl(device const float                 *sorted_act,
					   device const uchar                 *down_w,
					   device const MetalMoeTileDesc      *tile_map,
					   device float                       *sorted_out,
					   constant MetalMoeGroupedGgmlParams &p,
					   device const float                 *down_scale,
					   threadgroup T                      *sh_A,
					   threadgroup T                      *sh_B,
					   uint2                               tgid,
					   uint                                tid)
{
	const uint n0 = tgid.x * MPP_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	device float *Yt = sorted_out + ulong(td.m_start) * ulong(p.R);
	const MetalMppGgmlTile<QTYPE, T> bl{
		down_w + ulong(td.local_exp) * p.gate_exp_stride + ulong(n0) * ulong(p.gate_row_bytes),
		p.gate_row_bytes, min(MPP_BN, p.R - n0), p.K};
	const float ds = (p.g_has_scale != 0u) ? down_scale[td.local_exp * p.g_scale_stride_elems] : 1.0f;
	metal_mpp_gemm_store<T>(sh_A, sh_B, sorted_act + ulong(td.m_start) * ulong(p.K),
				0u, td.m_len, p.K, bl, Yt, Yt, 0u, n0, p.R, tid, ds);
}

#define DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(SUFFIX, QTYPE, T)                                       \
kernel void moe_grouped_gate_up_swiglu_##SUFFIX##_mpp(                                             \
		device const float                 *sorted_x   [[buffer(0)]],                      \
		device const uchar                 *gate_w     [[buffer(1)]],                      \
		device const uchar                 *up_w       [[buffer(2)]],                      \
		device const MetalMoeTileDesc      *tile_map   [[buffer(3)]],                      \
		device float                       *sorted_act [[buffer(4)]],                      \
		constant MetalMoeGroupedGgmlParams &p          [[buffer(5)]],                      \
		device const float                 *g_scale    [[buffer(6)]],                      \
		device const float                 *u_scale    [[buffer(7)]],                      \
		uint2 tgid                                      [[threadgroup_position_in_grid]],  \
		uint  tid                                       [[thread_index_in_threadgroup]])   \
{                                                                                                   \
	threadgroup T sh_A[MPP_TILE_ELEMS];                                                         \
	threadgroup T sh_Bg[MPP_TILE_ELEMS];                                                        \
	threadgroup T sh_Bu[MPP_TILE_ELEMS];                                                        \
	moe_grouped_gate_up_ggml_mpp_impl<QTYPE, T>(sorted_x, gate_w, up_w, tile_map, sorted_act,   \
						    p, g_scale, u_scale, sh_A, sh_Bg, sh_Bu,        \
						    tgid, tid);                                     \
}                                                                                                   \
kernel void moe_grouped_down_##SUFFIX##_mpp(                                                       \
		device const float                 *sorted_act [[buffer(0)]],                      \
		device const uchar                 *down_w     [[buffer(1)]],                      \
		device const MetalMoeTileDesc      *tile_map   [[buffer(2)]],                      \
		device float                       *sorted_out [[buffer(3)]],                      \
		constant MetalMoeGroupedGgmlParams &p          [[buffer(4)]],                      \
		device const float                 *down_scale [[buffer(5)]],                      \
		uint2 tgid                                      [[threadgroup_position_in_grid]],  \
		uint  tid                                       [[thread_index_in_threadgroup]])   \
{                                                                                                   \
	threadgroup T sh_A[MPP_TILE_ELEMS];                                                         \
	threadgroup T sh_B[MPP_TILE_ELEMS];                                                         \
	moe_grouped_down_ggml_mpp_impl<QTYPE, T>(sorted_act, down_w, tile_map, sorted_out, p,       \
						 down_scale, sh_A, sh_B, tgid, tid);                \
}

DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(f32,     GGML_F32,     half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(f16,     GGML_F16,     half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(bf16,    GGML_BF16,    bfloat)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(q4_0,    GGML_Q4_0,    half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(q4_1,    GGML_Q4_1,    half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(q5_0,    GGML_Q5_0,    half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(q5_1,    GGML_Q5_1,    half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(q8_0,    GGML_Q8_0,    half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(q4_k,    GGML_Q4_K,    half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(q5_k,    GGML_Q5_K,    half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(q6_k,    GGML_Q6_K,    half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(iq4_nl,  GGML_IQ4_NL,  half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(mxfp4,   GGML_MXFP4,   half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(nvfp4,   GGML_NVFP4,   half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(q2_k,    GGML_Q2_K,    half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(q3_k,    GGML_Q3_K,    half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(iq2_xxs, GGML_IQ2_XXS, half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(iq2_xs,  GGML_IQ2_XS,  half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(iq3_xxs, GGML_IQ3_XXS, half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(iq1_s,   GGML_IQ1_S,   half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(iq3_s,   GGML_IQ3_S,   half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(iq2_s,   GGML_IQ2_S,   half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(iq4_xs,  GGML_IQ4_XS,  half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(iq1_m,   GGML_IQ1_M,   half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(tq1_0,   GGML_TQ1_0,   half)
DEFINE_MOE_GROUPED_GGML_MPP_KERNELS(tq2_0,   GGML_TQ2_0,   half)

/*
 * Token-grouped Inkling 2 SiTU gate/up GEMM (indirect dispatch, one tile of <= 64 rows
 * of one local expert per threadgroup) with per-expert output scale gu_scale[exp_start + local_exp].
 */
template <uint QTYPE, typename T>
inline void moe_grouped_gate_up_situ_ggml_mpp_impl(device const float                     *sorted_x,
						   device const uchar                     *gate_up_w,
						   device const float                     *gu_scale,
						   device const MetalMoeTileDesc          *tile_map,
						   device float                           *sorted_act,
						   constant MetalMoeGroupedGgmlSituParams &p,
						   device const float                     *w_scale,
						   threadgroup T                          *sh_A,
						   threadgroup T                          *sh_Bg,
						   threadgroup T                          *sh_Bu,
						   uint2                                   tgid,
						   uint                                    tid)
{
	const uint n0 = tgid.x * MPP_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	const uint n_valid = min(MPP_BN, p.R - n0);
	device const uchar *Wg = gate_up_w + ulong(td.local_exp) * p.exp_stride +
				 ulong(n0) * ulong(p.row_bytes);
	const MetalMppGgmlTile<QTYPE, T> gate{Wg, p.row_bytes, n_valid, p.K};
	const MetalMppGgmlTile<QTYPE, T> up{Wg + p.up_base_offset, p.row_bytes, n_valid, p.K};
	const float ws = (p.has_w_scale != 0u) ? w_scale[td.local_exp * p.w_scale_stride_elems] : 1.0f;
	const float es = gu_scale[p.exp_start + td.local_exp] * ws;
	metal_mpp_gemm_situ_store<T>(sh_A, sh_Bg, sh_Bu,
				     sorted_x + ulong(td.m_start) * ulong(p.K),
				     0u, td.m_len, p.K, gate, up,
				     es, p.beta, p.linear_beta,
				     sorted_act + ulong(td.m_start) * ulong(p.R), n0, p.R, tid);
}

#define DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(SUFFIX, QTYPE, T)                                   \
kernel void moe_grouped_gate_up_situ_##SUFFIX##_mpp(                                                \
		device const float                     *sorted_x   [[buffer(0)]],                   \
		device const uchar                     *gate_up_w  [[buffer(1)]],                   \
		device const float                     *gu_scale   [[buffer(2)]],                   \
		device const MetalMoeTileDesc          *tile_map   [[buffer(3)]],                   \
		device float                           *sorted_act [[buffer(4)]],                   \
		constant MetalMoeGroupedGgmlSituParams &p          [[buffer(5)]],                   \
		device const float                     *w_scale    [[buffer(6)]],                   \
		uint2 tgid                                         [[threadgroup_position_in_grid]],\
		uint  tid                                          [[thread_index_in_threadgroup]]) \
{                                                                                                   \
	threadgroup T sh_A[MPP_TILE_ELEMS];                                                         \
	threadgroup T sh_Bg[MPP_TILE_ELEMS];                                                        \
	threadgroup T sh_Bu[MPP_TILE_ELEMS];                                                        \
	moe_grouped_gate_up_situ_ggml_mpp_impl<QTYPE, T>(sorted_x, gate_up_w, gu_scale, tile_map,   \
							 sorted_act, p, w_scale, sh_A, sh_Bg,       \
							 sh_Bu, tgid, tid);                         \
}

DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(f32,     GGML_F32,     half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(f16,     GGML_F16,     half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(bf16,    GGML_BF16,    bfloat)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(q4_0,    GGML_Q4_0,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(q4_1,    GGML_Q4_1,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(q5_0,    GGML_Q5_0,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(q5_1,    GGML_Q5_1,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(q8_0,    GGML_Q8_0,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(q4_k,    GGML_Q4_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(q5_k,    GGML_Q5_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(q6_k,    GGML_Q6_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(iq4_nl,  GGML_IQ4_NL,  half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(mxfp4,   GGML_MXFP4,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(nvfp4,   GGML_NVFP4,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(q2_k,    GGML_Q2_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(q3_k,    GGML_Q3_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(iq2_xxs, GGML_IQ2_XXS, half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(iq2_xs,  GGML_IQ2_XS,  half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(iq3_xxs, GGML_IQ3_XXS, half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(iq1_s,   GGML_IQ1_S,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(iq3_s,   GGML_IQ3_S,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(iq2_s,   GGML_IQ2_S,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(iq4_xs,  GGML_IQ4_XS,  half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(iq1_m,   GGML_IQ1_M,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(tq1_0,   GGML_TQ1_0,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MPP_KERNEL(tq2_0,   GGML_TQ2_0,   half)
#endif /* CINDER_ENGINE_METAL4_QUANT_GGML_METAL */
