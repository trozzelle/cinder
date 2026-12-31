/*
 * Cinder: engine/kernels/quant_ggml.metal
 *
 * 1-2 plane GGML block Metal 4 MSL kernels for 26 GGML types:
 *   F32 (0), F16 (1), Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7), Q8_0 (8),
 *   Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14),
 *   IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19), IQ4_NL (20), IQ3_S (21),
 *   IQ2_S (22), IQ4_XS (23), IQ1_M (29), BF16 (30), TQ1_0 (34), TQ2_0 (35),
 *   MXFP4 (39), NVFP4 (40)
 */
#ifndef CINDER_ENGINE_QUANT_GGML_METAL
#define CINDER_ENGINE_QUANT_GGML_METAL


/* -------------------------------------------------------------------------- */
/* Cooperative [64 x 32] weight tile loader (matrix-core GEMM B operand)       */
/*                                                                            */
/* 128 threads fill sh_B[64][LD]: thread t owns weight row n = t >> 1 and the  */
/* 16 k-elements [16 * (t & 1), +16) of the BK = 32 step starting at k0. Rows  */
/* >= n_valid and elements k >= K are zero filled. The same loader feeds the   */
/* Metal 3.1 simdgroup_matrix kernels (_mma, LD = 36) and the Metal 4 MPP      */
/* kernels (_mpp, LD = 32); Metal 3.1 scalar and simdgroup_matrix kernels      */
/* live in sibling quant_ggml_*.metal modules included only by metal_ops.metal */
/* so metal4_quant_ggml.metal pulls in only the shared decoders and loader.    */
/*                                                                            */
/* Block types (Q4_0 .. IQ4_NL, K-quants) always have K a multiple of their    */
/* block size, so a BK = 32 step never straddles a block; plain F32 / F16 /    */
/* BF16 rows may have any K and are bounds checked per element.                */
/* -------------------------------------------------------------------------- */


#include "metal/quant/ggml_decode_blocks.metal"
#include "metal/quant/ggml_decode_iq_tables_a.metal"
#include "metal/quant/ggml_decode_iq_tables_b.metal"
#include "metal/quant/ggml_decode_super.metal"

template <uint QTYPE, typename T_TILE, uint LD>
inline void ggml_load_b_tile(threadgroup T_TILE *sh_B,
			     device const uchar *W,
			     uint                row_bytes,
			     uint                n_valid,
			     uint                k0,
			     uint                K,
			     uint                tid)
{
	const uint n = tid >> 1;
	const uint h = tid & 1u;
	float v[16];
	if (n < n_valid) {
		ggml_decode16<QTYPE>(W + ulong(n) * ulong(row_bytes), k0, h, K, v);
	} else {
		#pragma unroll
		for (uint t = 0u; t < 16u; t++)
			v[t] = 0.0f;
	}
	threadgroup T_TILE *dst = sh_B + n * LD + h * 16u;
	#pragma unroll
	for (uint t = 0u; t < 16u; t++)
		dst[t] = T_TILE(v[t]);
}

#endif /* CINDER_ENGINE_QUANT_GGML_METAL */
