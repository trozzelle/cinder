/*
 * Cinder: engine/kernels/metal4_mpp.metal
 *
 * Shared Metal 4 (-std=metal4.0) matrix-core GEMM scaffold built on
 * MetalPerformancePrimitives mpp::tensor_ops::matmul2d (Apple M5-class Neural
 * Accelerators), used by every metal4_quant_<fmt>.metal module:
 *
 *   C[64 x 64] = A[64 x K] * B[64 x K]^T       (FP32 accumulation)
 *
 *   matmul2d_descriptor(64, 64, 32, transpose_left = false, transpose_right = true,
 *                       relaxed_precision = false, multiply_accumulate)
 *   execution_simdgroups<4> = 128 threads
 *
 * Operands are staged through two dense threadgroup tiles (half, or bfloat for BF16
 * weights) wrapped as tensor<threadgroup T, extents<int32_t, 32, 64>, tensor_inline>
 * (dim 0 = the contiguous K = 32 axis, dim 1 = 64 rows):
 *   sh_A[64][32]  activations  X[m0 + r, k0 + c]   (zero padded OOB)
 *   sh_B[64][32]  weights      W[n0 + r, k0 + c]   (dequantized by the owning
 *                              format's tile loader, zero padded)
 * and accumulated in a cooperative_tensor<float>. The bounds-checked bias / fused
 * SwiGLU epilogue runs on the cooperative tensor (is_valid_element +
 * get_multidimensional_index) and stores straight to device memory.
 *
 * The format-specific B operand is injected through a small loader object with
 *     void load(threadgroup T *sh_B, uint k0, uint tid) thread const;
 * so this file stays format agnostic. Helper names are prefixed metal_mpp_* and must
 * not be redefined by metal4_quant_*.metal (ADR 0002 Invariant 6).
 */
#ifndef CINDER_ENGINE_METAL4_MPP_METAL
#define CINDER_ENGINE_METAL4_MPP_METAL

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant uint MPP_BM         = 64u;
constant uint MPP_BN         = 64u;
constant uint MPP_BK         = 32u;
constant uint MPP_LD         = 32u; /* dense row stride of the tensor_inline tiles */
constant uint MPP_THREADS    = 128u;
constant uint MPP_TILE_ELEMS = 64u * 32u;

static_assert(MPP_BM == METAL_MATMUL_BM_MPP && MPP_BN == METAL_MATMUL_BN &&
	      MPP_THREADS == METAL_MATMUL_THREADS && MPP_LD == MPP_BK,
	      "metal4_mpp.metal tile geometry must match metal_params.h host dispatch geometry");

/*
 * sh_A[r * MPP_LD + c] = T(X[(m0 + r) * K + k0 + c]) for r < 64, c < 32, zero outside
 * [0, M) x [0, K). Each simdgroup reads one 128-byte row segment per iteration.
 */
template <typename T>
inline void metal_mpp_load_a_tile(threadgroup T       *sh_A,
				  device const float  *X,
				  uint                 m0,
				  uint                 k0,
				  uint                 M,
				  uint                 K,
				  uint                 tid)
{
	const uint c = tid & 31u;
	const uint r = tid >> 5;
	const uint k = k0 + c;
	#pragma unroll
	for (uint i = 0u; i < MPP_BM / 4u; i++) {
		const uint rr = r + i * 4u;
		const uint m  = m0 + rr;
		float v = 0.0f;
		if (m < M && k < K)
			v = X[ulong(m) * ulong(K) + ulong(k)];
		sh_A[rr * MPP_LD + c] = T(v);
	}
}

/*
 * Dense / grouped-down GEMM with a bias-capable epilogue:
 *   Y[(m0 + m) * R + n0 + n] = sum_k A[m, k] * B[n, k] (+ bias[n0 + n])
 * for the tile rows m < M and columns n0 + n < R only. All 128 threads must call it
 * with threadgroup-uniform arguments.
 */
template <typename T, typename BLoad>
inline void metal_mpp_gemm_store(threadgroup T        *sh_A,
				 threadgroup T        *sh_B,
				 device const float   *X,
				 uint                  m0,
				 uint                  M,
				 uint                  K,
				 thread const BLoad   &bl,
				 device float         *Y,
				 device const float   *bias,
				 uint                  has_bias,
				 uint                  n0,
				 uint                  R,
				 uint                  tid,
				 float                 out_scale = 1.0f)
{
	using tile_t = tensor<threadgroup T, extents<int32_t, 32, 64>, tensor_inline>;
	constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
		64, 64, 32, false, true, false,
		mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
	mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

	tile_t tA(sh_A, extents<int32_t, 32, 64>());
	tile_t tB(sh_B, extents<int32_t, 32, 64>());
	auto cT = op.get_destination_cooperative_tensor<tile_t, tile_t, float>();

	#pragma unroll
	for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
		if (cT.is_valid_element(i))
			cT[i] = 0.0f;
	}

	for (uint k0 = 0u; k0 < K; k0 += MPP_BK) {
		metal_mpp_load_a_tile<T>(sh_A, X, m0, k0, M, K, tid);
		bl.load(sh_B, k0, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		op.run(tA, tB, cT);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	#pragma unroll
	for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
		if (cT.is_valid_element(i)) {
			const auto idx = cT.get_multidimensional_index(i);
			const uint n   = n0 + uint(idx[0]);
			const uint m   = m0 + uint(idx[1]);
			if (m < M && n < R)
				Y[ulong(m) * ulong(R) + ulong(n)] =
					cT[i] * out_scale + ((has_bias != 0u) ? bias[n] : 0.0f);
		}
	}
}

/*
 * Shared dual-B cooperative-tensor GEMM core: computes
 *   cG = X . Bg^T, cU = X . Bu^T
 * over a 64 x 64 tile sharing sh_A, then hands each valid (m, n, cG, cU) to `epilogue.store`.
 */
template <typename T, typename BLoadGate, typename BLoadUp, typename Epilogue>
inline void metal_mpp_gemm_pair_exec(threadgroup T          *sh_A,
				     threadgroup T          *sh_Bg,
				     threadgroup T          *sh_Bu,
				     device const float     *X,
				     uint                    m0,
				     uint                    M,
				     uint                    K,
				     thread const BLoadGate &gate,
				     thread const BLoadUp   &up,
				     thread const Epilogue  &epilogue,
				     uint                    n0,
				     uint                    R,
				     uint                    tid)
{
	using tile_t = tensor<threadgroup T, extents<int32_t, 32, 64>, tensor_inline>;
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
		if (cG.is_valid_element(i)) {
			cG[i] = 0.0f;
			cU[i] = 0.0f;
		}
	}

	for (uint k0 = 0u; k0 < K; k0 += MPP_BK) {
		metal_mpp_load_a_tile<T>(sh_A, X, m0, k0, M, K, tid);
		gate.load(sh_Bg, k0, tid);
		up.load(sh_Bu, k0, tid);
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
			const uint m   = m0 + uint(idx[1]);
			if (m < M && n < R)
				epilogue.store(ulong(m) * ulong(R) + ulong(n), cG[i], cU[i]);
		}
	}
}

struct MetalMppSwigluEpilogue {
	device float *Y;
	float         g_scale;
	float         u_scale;
	inline void store(ulong off, float g, float u) const
	{
		Y[off] = silu_f32(g * g_scale) * (u * u_scale);
	}
};

struct MetalMppSituEpilogue {
	device float *Y;
	float         es;
	float         beta;
	float         linear_beta;
	inline void store(ulong off, float g, float u) const
	{
		Y[off] = situ_f32(g * es, u * es, beta, linear_beta);
	}
};

struct MetalMppPairStoreEpilogue {
	device float *YG;
	device float *YU;
	inline void store(ulong off, float g, float u) const
	{
		YG[off] = g;
		YU[off] = u;
	}
};

/*
 * Grouped-MoE gate/up GEMM with the SwiGLU epilogue fused on the cooperative tensors:
 *   Y[(m0 + m) * R + n0 + n] = silu(gate[m, n]) * up[m, n]
 */
template <typename T, typename BLoadGate, typename BLoadUp>
inline void metal_mpp_gemm_swiglu_store(threadgroup T          *sh_A,
					threadgroup T          *sh_Bg,
					threadgroup T          *sh_Bu,
					device const float     *X,
					uint                    m0,
					uint                    M,
					uint                    K,
					thread const BLoadGate &gate,
					thread const BLoadUp   &up,
					device float           *Y,
					uint                    n0,
					uint                    R,
					uint                    tid,
					float                   g_scale = 1.0f,
					float                   u_scale = 1.0f)
{
	MetalMppSwigluEpilogue ep{Y, g_scale, u_scale};
	metal_mpp_gemm_pair_exec<T>(sh_A, sh_Bg, sh_Bu, X, m0, M, K, gate, up, ep, n0, R, tid);
}

/*
 * Grouped-MoE gate/up GEMM with separate dual stores:
 *   YG[(m0 + m) * R + n0 + n] = gate[m, n], YU[...] = up[m, n]
 * (used when a follow-up epilogue applies output rotation before SwiGLU).
 */
template <typename T, typename BLoadGate, typename BLoadUp>
inline void metal_mpp_gemm_pair_store(threadgroup T          *sh_A,
				      threadgroup T          *sh_Bg,
				      threadgroup T          *sh_Bu,
				      device const float     *X,
				      uint                    m0,
				      uint                    M,
				      uint                    K,
				      thread const BLoadGate &gate,
				      thread const BLoadUp   &up,
				      device float           *YG,
				      device float           *YU,
				      uint                    n0,
				      uint                    R,
				      uint                    tid)
{
	MetalMppPairStoreEpilogue ep{YG, YU};
	metal_mpp_gemm_pair_exec<T>(sh_A, sh_Bg, sh_Bu, X, m0, M, K, gate, up, ep, n0, R, tid);
}

/*
 * Grouped-MoE gate/up GEMM with the Inkling 2 SiTU epilogue and per-expert output
 * scale `es` fused on the cooperative tensors.
 */
template <typename T, typename BLoadGate, typename BLoadUp>
inline void metal_mpp_gemm_situ_store(threadgroup T          *sh_A,
				      threadgroup T          *sh_Bg,
				      threadgroup T          *sh_Bu,
				      device const float     *X,
				      uint                    m0,
				      uint                    M,
				      uint                    K,
				      thread const BLoadGate &gate,
				      thread const BLoadUp   &up,
				      float                   es,
				      float                   beta,
				      float                   linear_beta,
				      device float           *Y,
				      uint                    n0,
				      uint                    R,
				      uint                    tid)
{
	MetalMppSituEpilogue ep{Y, es, beta, linear_beta};
	metal_mpp_gemm_pair_exec<T>(sh_A, sh_Bg, sh_Bu, X, m0, M, K, gate, up, ep, n0, R, tid);
}

#endif /* CINDER_ENGINE_METAL4_MPP_METAL */
