/*
 * Cinder: engine/kernels/metal_mma.metal
 *
 * Shared Metal 3.1 simdgroup_matrix GEMM engine used by every format-owning
 * kernel module (quant_ggml / quant_mlx / quant_fp8):
 *
 *   C[BM x BN] = A[BM x K] * B[BN x K]^T       (FP32 accumulation)
 *
 *   BM = 32 tokens, BN = 64 output rows, BK = 32, 128 threads (4 simdgroups
 *   arranged 2 x 2 over the 32 x 64 tile; each simdgroup owns a 16 x 32 patch
 *   = 2 x 4 simdgroup_float8x8 accumulators).
 *
 * Operands are staged through threadgroup memory as half (bfloat for BF16
 * weights) with a +4 element row pad (row stride MMA_LD = 36):
 *   sh_A[BM][MMA_LD]  activations  X[m0 + r, k0 + c]   (zero padded OOB)
 *   sh_B[BN][MMA_LD]  weights      W[n0 + r, k0 + c]   (dequantized by the
 *                                  owning format's tile loader, zero padded)
 * After the K loop the same threadgroup allocation is re-used as the FP32
 * staging tile sh_C[BM * BN] (8 KiB) for the bounds-checked epilogue.
 *
 * Everything format specific (dequantization) lives in the format modules; this
 * file only owns the matrix-core mechanics. Helper names are prefixed
 * metal_mma_* and must not be redefined elsewhere (ADR 0002 Invariant 6).
 */
#ifndef CINDER_ENGINE_METAL_MMA_METAL
#define CINDER_ENGINE_METAL_MMA_METAL

constant uint MMA_BM      = 32u;
constant uint MMA_BN      = 64u;
constant uint MMA_BK      = 32u;
constant uint MMA_PAD     = 4u;
constant uint MMA_LD      = 36u; /* MMA_BK + MMA_PAD */
constant uint MMA_THREADS = 128u;

/* Threadgroup floats needed by a single-accumulator kernel (sh_C aliases sh_A + sh_B). */
constant uint MMA_SMEM_FLOATS = 32u * 64u;
/* ... and by a gate/up kernel (sh_A + two sh_B tiles; the epilogue re-uses the front). */
constant uint MMA_SMEM_GATE_UP_FLOATS = (32u * 36u + 2u * 64u * 36u) / 2u;

static_assert(MMA_BM == METAL_MATMUL_BM_MMA && MMA_BN == METAL_MATMUL_BN &&
	      MMA_THREADS == METAL_MATMUL_THREADS && MMA_LD == MMA_BK + MMA_PAD,
	      "metal_mma.metal tile geometry must match metal_params.h host dispatch geometry");

inline void metal_mma_zero_acc(thread simdgroup_float8x8 (&acc)[2][4])
{
	#pragma unroll
	for (uint i = 0u; i < 2u; i++) {
		#pragma unroll
		for (uint j = 0u; j < 4u; j++)
			acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
	}
}

/*
 * sh_A[r * MMA_LD + c] = T_MMA(X[(m0 + r) * K + k0 + c]) for r < BM, c < BK,
 * zero outside [0, M) x [0, K). Each simdgroup reads one 128-byte row segment
 * per iteration (fully coalesced) and writes it contiguously.
 */
template <typename T_MMA>
inline void metal_mma_load_a_tile(threadgroup T_MMA   *sh_A,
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
	for (uint i = 0u; i < MMA_BM / 4u; i++) {
		const uint rr = r + i * 4u;
		const uint m  = m0 + rr;
		float v = 0.0f;
		if (m < M && k < K)
			v = X[ulong(m) * ulong(K) + ulong(k)];
		sh_A[rr * MMA_LD + c] = T_MMA(v);
	}
}

/* One BK = 32 step: 4 x (2 A fragments x 4 B fragments) 8x8x8 multiply-accumulates. */
template <typename T_MMA>
inline void metal_mma_kstep(threadgroup const T_MMA          *sh_A,
			    threadgroup const T_MMA          *sh_B,
			    thread simdgroup_float8x8 (&acc)[2][4],
			    uint                              sg_m,
			    uint                              sg_n)
{
	#pragma unroll
	for (uint kk = 0u; kk < MMA_BK / 8u; kk++) {
		simdgroup_matrix<T_MMA, 8, 8> a[2];
		simdgroup_matrix<T_MMA, 8, 8> b[4];
		#pragma unroll
		for (uint i = 0u; i < 2u; i++)
			simdgroup_load(a[i], sh_A + (sg_m * 16u + i * 8u) * MMA_LD + kk * 8u, MMA_LD);
		#pragma unroll
		for (uint j = 0u; j < 4u; j++)
			simdgroup_load(b[j], sh_B + (sg_n * 32u + j * 8u) * MMA_LD + kk * 8u, MMA_LD,
				       ulong2(0, 0), true);
		#pragma unroll
		for (uint i = 0u; i < 2u; i++) {
			#pragma unroll
			for (uint j = 0u; j < 4u; j++)
				simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
		}
	}
}

/* Same as metal_mma_kstep for a gate/up pair sharing the A fragments. */
template <typename T_MMA>
inline void metal_mma_kstep2(threadgroup const T_MMA          *sh_A,
			     threadgroup const T_MMA          *sh_B0,
			     threadgroup const T_MMA          *sh_B1,
			     thread simdgroup_float8x8 (&acc0)[2][4],
			     thread simdgroup_float8x8 (&acc1)[2][4],
			     uint                              sg_m,
			     uint                              sg_n)
{
	#pragma unroll
	for (uint kk = 0u; kk < MMA_BK / 8u; kk++) {
		simdgroup_matrix<T_MMA, 8, 8> a[2];
		simdgroup_matrix<T_MMA, 8, 8> b[4];
		#pragma unroll
		for (uint i = 0u; i < 2u; i++)
			simdgroup_load(a[i], sh_A + (sg_m * 16u + i * 8u) * MMA_LD + kk * 8u, MMA_LD);
		#pragma unroll
		for (uint j = 0u; j < 4u; j++)
			simdgroup_load(b[j], sh_B0 + (sg_n * 32u + j * 8u) * MMA_LD + kk * 8u, MMA_LD,
				       ulong2(0, 0), true);
		#pragma unroll
		for (uint i = 0u; i < 2u; i++) {
			#pragma unroll
			for (uint j = 0u; j < 4u; j++)
				simdgroup_multiply_accumulate(acc0[i][j], a[i], b[j], acc0[i][j]);
		}
		#pragma unroll
		for (uint j = 0u; j < 4u; j++)
			simdgroup_load(b[j], sh_B1 + (sg_n * 32u + j * 8u) * MMA_LD + kk * 8u, MMA_LD,
				       ulong2(0, 0), true);
		#pragma unroll
		for (uint i = 0u; i < 2u; i++) {
			#pragma unroll
			for (uint j = 0u; j < 4u; j++)
				simdgroup_multiply_accumulate(acc1[i][j], a[i], b[j], acc1[i][j]);
		}
	}
}

/* Stage the BM x BN FP32 accumulator tile into sh_C (row stride MMA_BN). */
inline void metal_mma_stage_acc(threadgroup float                    *sh_C,
				thread simdgroup_float8x8 (&acc)[2][4],
				uint                                  sg_m,
				uint                                  sg_n)
{
	#pragma unroll
	for (uint i = 0u; i < 2u; i++) {
		#pragma unroll
		for (uint j = 0u; j < 4u; j++)
			simdgroup_store(acc[i][j],
					sh_C + (sg_m * 16u + i * 8u) * MMA_BN + sg_n * 32u + j * 8u,
					MMA_BN);
	}
}

/*
 * Coalesced, bounds-checked write of sh_C (+ optional bias[col]) to
 * Y[(m0 + r) * R + n0 + c]. Rows >= M and columns >= R are never written.
 */
inline void metal_mma_write_tile(threadgroup const float *sh_C,
				 device float            *Y,
				 device const float      *bias,
				 uint                     has_bias,
				 uint                     m0,
				 uint                     n0,
				 uint                     M,
				 uint                     R,
				 uint                     tid,
				 float                    out_scale = 1.0f)
{
	const uint c = tid & 63u;
	const uint r = tid >> 6;
	const uint n = n0 + c;
	if (n >= R)
		return;
	const float bv = (has_bias != 0u) ? bias[n] : 0.0f;
	#pragma unroll
	for (uint i = 0u; i < MMA_BM / 2u; i++) {
		const uint rr = r + i * 2u;
		const uint m  = m0 + rr;
		if (m < M)
			Y[ulong(m) * ulong(R) + ulong(n)] = sh_C[rr * MMA_BN + c] * out_scale + bv;
	}
}

/* Dense epilogue: Y[m, n] = acc[m, n] * out_scale + bias[n] (bounds checked). */
inline void metal_mma_epilogue_store(threadgroup float                    *sh_C,
				     device float                         *Y,
				     device const float                   *bias,
				     uint                                  has_bias,
				     thread simdgroup_float8x8 (&acc)[2][4],
				     uint                                  m0,
				     uint                                  n0,
				     uint                                  M,
				     uint                                  R,
				     uint                                  sg_m,
				     uint                                  sg_n,
				     uint                                  tid,
				     float                                 out_scale = 1.0f)
{
	/* every simdgroup must finish reading sh_A / sh_B before sh_C aliases them */
	threadgroup_barrier(mem_flags::mem_threadgroup);
	metal_mma_stage_acc(sh_C, acc, sg_m, sg_n);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	metal_mma_write_tile(sh_C, Y, bias, has_bias, m0, n0, M, R, tid, out_scale);
}

/*
 * Grouped-MoE gate/up epilogue: act = silu(gate) * up fused on the accumulators
 * (both fragments share one element layout, so the product is applied
 * element-wise in registers), staged through sh_C and written once.
 */
inline void metal_mma_epilogue_swiglu_store(threadgroup float                    *sh_C,
					    device float                         *Y,
					    thread simdgroup_float8x8 (&acc_gate)[2][4],
					    thread simdgroup_float8x8 (&acc_up)[2][4],
					    uint                                  m0,
					    uint                                  n0,
					    uint                                  M,
					    uint                                  R,
					    uint                                  sg_m,
					    uint                                  sg_n,
					    uint                                  tid,
					    float                                 g_scale = 1.0f,
					    float                                 u_scale = 1.0f)
{
	#pragma unroll
	for (uint i = 0u; i < 2u; i++) {
		#pragma unroll
		for (uint j = 0u; j < 4u; j++) {
			thread auto &g = acc_gate[i][j].thread_elements();
			thread auto &u = acc_up[i][j].thread_elements();
			g[0] = silu_f32(g[0] * g_scale) * (u[0] * u_scale);
			g[1] = silu_f32(g[1] * g_scale) * (u[1] * u_scale);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	metal_mma_stage_acc(sh_C, acc_gate, sg_m, sg_n);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	metal_mma_write_tile(sh_C, Y, Y, 0u, m0, n0, M, R, tid);
}

/*
 * Grouped-MoE gate/up epilogue with the Inkling 2 SiTU activation and per-expert
 * output scale `es` applied to both gate and up accumulators in registers.
 */
inline void metal_mma_epilogue_situ_store(threadgroup float                    *sh_C,
					  device float                         *Y,
					  thread simdgroup_float8x8 (&acc_gate)[2][4],
					  thread simdgroup_float8x8 (&acc_up)[2][4],
					  float                                 es,
					  float                                 beta,
					  float                                 linear_beta,
					  uint                                  m0,
					  uint                                  n0,
					  uint                                  M,
					  uint                                  R,
					  uint                                  sg_m,
					  uint                                  sg_n,
					  uint                                  tid)
{
	#pragma unroll
	for (uint i = 0u; i < 2u; i++) {
		#pragma unroll
		for (uint j = 0u; j < 4u; j++) {
			thread auto &g = acc_gate[i][j].thread_elements();
			thread auto &u = acc_up[i][j].thread_elements();
			g[0] = situ_f32(g[0] * es, u[0] * es, beta, linear_beta);
			g[1] = situ_f32(g[1] * es, u[1] * es, beta, linear_beta);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	metal_mma_stage_acc(sh_C, acc_gate, sg_m, sg_n);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	metal_mma_write_tile(sh_C, Y, Y, 0u, m0, n0, M, R, tid);
}

#endif /* CINDER_ENGINE_METAL_MMA_METAL */
