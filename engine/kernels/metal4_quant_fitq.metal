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
	metal_mpp_gemm_store<half>(sh_A, sh_B, X_rot + ulong(p.x_elem_offset), m0, p.n_tokens, p.K,
				   bl, Y + ulong(p.y_elem_offset), bias, add_bias_now, n0, p.R, tid);
}

#endif /* CINDER_ENGINE_METAL4_QUANT_FITQ_METAL */
