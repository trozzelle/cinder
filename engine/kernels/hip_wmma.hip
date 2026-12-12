/*
 * Cinder: engine/kernels/hip_wmma.hip
 *
 * Shared RDNA 4 (gfx1201, Wave32) matrix-core (WMMA) engine, included by
 * hip_common.hip and therefore visible to every kernel module. Owns the
 * format-agnostic pieces only:
 *   - 16x16x16 fragment layout helpers (the single place that encodes the
 *     lane <-> (row, k) mapping of the A/B operands and of the C/D accumulator)
 *   - v_wmma_f32_16x16x16_{f16,bf16,fp8_fp8} step wrappers
 *   - 64x64x32 block-tile geometry, activation tile loaders, K-step drivers
 *     and bounds-checked epilogues (bias store, fused SwiGLU store)
 *   - OCP FP8 E4M3FN activation encoder + FP8 activation tile helpers
 *   - the grouped-MoE tile descriptor shared by moe_group_tokens and the
 *     per-format grouped GEMM kernels
 * Per-format weight tile decoders live in quant_<fmt>.hip.
 *
 * Block geometry (128 threads = 4 wave32s arranged 2 x 2):
 *   wave -> (wm = wave >> 1, wn = wave & 1); each wave owns a 32 x 32 sub-tile
 *   of the 64 x 64 output tile as 2 x 2 WMMA fragments (f32x8 c[2][2]).
 *   LDS operand tiles are row-major [64 rows][WMMA_LDS = 32 + 4 elements].
 *
 * RDNA 4 wave32 fragment layout for D[m, n] = sum_k A[m, k] * B[n, k]
 * (A is [M=16, K=16], B is [N=16, K=16], both K-contiguous per lane):
 *   idx = lane & 15, hw = lane >> 4
 *   A operand:  lane holds A[m = idx][k = hw * 8 + i], i = 0..7
 *   B operand:  lane holds B[n = idx][k = hw * 8 + i], i = 0..7
 *   C/D:        lane holds column n = idx, VGPR e holds row m = hw * 8 + e
 * If a live lane probe ever reports a transposed A/B or C/D mapping, the fix
 * is confined to wmma_load_a_16x16 / wmma_load_b_16x16 / wmma_c_row / wmma_c_col.
 */
#ifndef CINDER_HIP_WMMA_HIP
#define CINDER_HIP_WMMA_HIP

#include "hip_common.hip"
#ifdef __CUDACC__
static constexpr uint32_t WMMA_PAD = 8u; /* 16-byte aligned LDS rows for ldmatrix */
#define CINDER_HAS_NATIVE_I8_WMMA 0
#include "cuda_wmma.cuh"
#else
static constexpr uint32_t WMMA_PAD = 4u; /* LDS row padding (elements) */
#define CINDER_HAS_NATIVE_I8_WMMA 1
typedef _Float16 f16x8  __attribute__((ext_vector_type(8)));
typedef __bf16   bf16x8 __attribute__((ext_vector_type(8)));
typedef float    f32x8  __attribute__((ext_vector_type(8)));
#if CINDER_HAS_NATIVE_FP8_WMMA || CINDER_HAS_NATIVE_I8_WMMA
typedef int      i32x2  __attribute__((ext_vector_type(2)));
typedef int      i32x8  __attribute__((ext_vector_type(8)));
static constexpr uint32_t WMMA_I8_LDS  = 40u; /* 32 int8 K + 8 B pad (8-byte aligned ds_read_b64) */
#endif
#endif

static constexpr uint32_t WMMA_BM      = 64u; /* output tile rows (tokens)        */
static constexpr uint32_t WMMA_BN      = 64u; /* output tile cols (weight rows)   */
static constexpr uint32_t WMMA_BK      = 32u; /* K elements staged per LDS step   */
static constexpr uint32_t WMMA_LDS     = WMMA_BK + WMMA_PAD;
static constexpr uint32_t WMMA_THREADS = 128u;
/* One grouped-MoE work tile: sorted rows [m_start, m_start + m_len) owned by local_exp.
 * Layout-identical to cinder::MoeGroupTileDesc (engine/moe_grouping.h); m_len <= WMMA_BM. */
struct HipMoeTile {
	uint32_t local_exp;
	uint32_t m_start;
	uint32_t m_len;
	uint32_t pad;
};
static_assert(sizeof(HipMoeTile) == 16u, "HipMoeTile must be 16 bytes");

/* Operand element type -> WMMA fragment vector type. */
template <typename T>
struct WmmaVec;
template <>
struct WmmaVec<gpu_f16> {
	typedef f16x8 type;
};
template <>
struct WmmaVec<gpu_bf16> {
	typedef bf16x8 type;
};

/* -------------------------------------------------------------------------- */
/* Fragment layout helpers (gfx1201 inline under HIP; Ampere via cuda_wmma)   */
/* -------------------------------------------------------------------------- */

#ifndef __CUDACC__
/* A fragment: lane -> A[row_base + (lane & 15)][k_base + (lane >> 4) * 8 + i], i = 0..7 */
template <typename V, typename T>
__device__ __forceinline__ V wmma_load_a_16x16(const T *sh,
					       uint32_t ld,
					       uint32_t row_base,
					       uint32_t k_base,
					       uint32_t lane)
{
	const T *p = sh + static_cast<size_t>(row_base + (lane & 15u)) * ld +
		     (k_base + ((lane >> 4) << 3));
	V v;
	gpu_memcpy(&v, p, sizeof(V));
	return v;
}

/* B fragment: lane -> B[row_base + (lane & 15)][k_base + (lane >> 4) * 8 + i], i = 0..7 */
template <typename V, typename T>
__device__ __forceinline__ V wmma_load_b_16x16(const T *sh,
					       uint32_t ld,
					       uint32_t row_base,
					       uint32_t k_base,
					       uint32_t lane)
{
	const T *p = sh + static_cast<size_t>(row_base + (lane & 15u)) * ld +
		     (k_base + ((lane >> 4) << 3));
	V v;
	gpu_memcpy(&v, p, sizeof(V));
	return v;
}

#if CINDER_HAS_NATIVE_FP8_WMMA
/* FP8 A/B fragment: 8 consecutive K bytes of row (lane & 15) starting at k_base + (lane >> 4) * 8 */
__device__ __forceinline__ i32x2 wmma_load_fp8_16x16(const uint8_t *sh,
						     uint32_t       ld,
						     uint32_t       row_base,
						     uint32_t       k_base,
						     uint32_t       lane)
{
	const uint8_t *p = sh + static_cast<size_t>(row_base + (lane & 15u)) * ld +
			   (k_base + ((lane >> 4) << 3));
	i32x2 v;
	gpu_memcpy(&v, p, sizeof(v));
	return v;
}
#endif

#if CINDER_HAS_NATIVE_FP8_WMMA
/* Signed INT8 A/B fragment: 8 consecutive K bytes of row (lane & 15) at k_base + (lane >> 4) * 8 */
__device__ __forceinline__ i32x2 wmma_load_i8_16x16(const int8_t *sh,
						    uint32_t      ld,
						    uint32_t      row_base,
						    uint32_t      k_base,
						    uint32_t      lane)
{
	const int8_t *p = sh + static_cast<size_t>(row_base + (lane & 15u)) * ld +
			  (k_base + ((lane >> 4) << 3));
	i32x2 v;
	gpu_memcpy(&v, p, sizeof(v));
	return v;
}
#endif

/* C/D fragment coordinates: lane holds column wmma_c_col(lane, e); VGPR e holds row wmma_c_row(lane, e). */
__device__ __forceinline__ uint32_t wmma_c_col(uint32_t lane, uint32_t e = 0u)
{
	(void)e;
	return lane & 15u;
}

__device__ __forceinline__ uint32_t wmma_c_row(uint32_t lane, uint32_t e)
{
	return ((lane >> 4) << 3) + e;
}

/*
 * Online softmax across one 16 x 16 score fragment `sv` on RDNA 4's 16-lane-per-row layout:
 * each lane holds 1 column (lane & 15) for 8 rows (e = 0..7) inside its half-wave (xor 8,4,2,1).
 */
template <uint32_t MAX_DT>
__device__ __forceinline__ void wmma_flash_softmax_16x16(const f32x8 &sv,
							 float (&m_reg)[8],
							 float (&l_reg)[8],
							 f32x8 (&o)[MAX_DT],
							 uint32_t     n_dt,
							 gpu_f16     *sh_P_wave,
							 uint32_t     p_ld,
							 uint32_t     lane)
{
	const uint32_t col = wmma_c_col(lane, 0u);
#pragma unroll
	for (uint32_t e = 0u; e < 8u; e++) {
		const uint32_t row   = wmma_c_row(lane, e);
		const float    s_val = sv[e];
		float          m_blk = s_val;
		m_blk = fmaxf(m_blk, gpu_shfl_xor(m_blk, 8));
		m_blk = fmaxf(m_blk, gpu_shfl_xor(m_blk, 4));
		m_blk = fmaxf(m_blk, gpu_shfl_xor(m_blk, 2));
		m_blk = fmaxf(m_blk, gpu_shfl_xor(m_blk, 1));
		const float m_new = fmaxf(m_reg[e], m_blk);
		const float alpha = (l_reg[e] > 0.0f) ? expf(m_reg[e] - m_new) : 0.0f;
		const float p_val = (s_val > -1e30f) ? expf(s_val - m_new) : 0.0f;
		float       l_blk = p_val;
		l_blk += gpu_shfl_xor(l_blk, 8);
		l_blk += gpu_shfl_xor(l_blk, 4);
		l_blk += gpu_shfl_xor(l_blk, 2);
		l_blk += gpu_shfl_xor(l_blk, 1);
		l_reg[e] = l_reg[e] * alpha + l_blk;
		m_reg[e] = m_new;
#pragma unroll
		for (uint32_t dt = 0u; dt < MAX_DT; dt++) {
			if (dt < n_dt)
				o[dt][e] *= alpha;
		}
		sh_P_wave[row * p_ld + col] = gpu_f16_from_f32(p_val);
	}
}

/* -------------------------------------------------------------------------- */
/* v_wmma_f32_16x16x16 step wrappers                                           */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ f32x8 wmma_step_f16(const f16x8 &a, const f16x8 &b, const f32x8 &c)
{
	return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ f32x8 wmma_step_bf16(const bf16x8 &a, const bf16x8 &b, const f32x8 &c)
{
	return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

#if CINDER_HAS_NATIVE_FP8_WMMA
__device__ __forceinline__ f32x8 wmma_step_fp8_fp8(const i32x2 &a, const i32x2 &b, const f32x8 &c)
{
	return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}
#endif
#endif /* !__CUDACC__ */

/* Bounds-checked store of one 16x16 C/D fragment (optionally adding bias[col]). */
__device__ __forceinline__ void wmma_store_c_16x16(float       *dst,
						   uint32_t     ld,
						   uint32_t     row_base,
						   uint32_t     col_base,
						   uint32_t     rows_valid,
						   uint32_t     cols_valid,
						   const float *bias,
						   const f32x8 &c,
						   uint32_t     lane,
						   float        out_scale = 1.0f)
{
#pragma unroll
	for (uint32_t e = 0u; e < 8u; e++) {
		const uint32_t col = col_base + wmma_c_col(lane, e);
		const uint32_t row = row_base + wmma_c_row(lane, e);
		if (col < cols_valid && row < rows_valid) {
			const float bv = (bias != nullptr) ? bias[col] : 0.0f;
			dst[static_cast<uint64_t>(row) * ld + col] = c[e] * out_scale + bv;
		}
	}
}

#if CINDER_HAS_NATIVE_I8_WMMA
__device__ __forceinline__ i32x8 wmma_step_i8(const i32x2 &a, const i32x2 &b, const i32x8 &c)
{
	return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

__device__ __forceinline__ i32x8 wmma_zero_acc_i32()
{
	return i32x8{0, 0, 0, 0, 0, 0, 0, 0};
}
#endif
/* Operand-type overloads so templated K-steps pick the right instruction. */
__device__ __forceinline__ f32x8 wmma_step(const f16x8 &a, const f16x8 &b, const f32x8 &c)
{
	return wmma_step_f16(a, b, c);
}

__device__ __forceinline__ f32x8 wmma_step(const bf16x8 &a, const bf16x8 &b, const f32x8 &c)
{
	return wmma_step_bf16(a, b, c);
}

#if CINDER_HAS_NATIVE_FP8_WMMA
__device__ __forceinline__ f32x8 wmma_step(const i32x2 &a, const i32x2 &b, const f32x8 &c)
{
	return wmma_step_fp8_fp8(a, b, c);
}
#endif

__device__ __forceinline__ f32x8 wmma_zero_acc()
{
	f32x8 z;
#pragma unroll
	for (uint32_t i = 0u; i < 8u; i++)
		z[i] = 0.0f;
	return z;
}

/* -------------------------------------------------------------------------- */
/* LDS element packing helpers (f16 / bf16 operand tiles)                     */
/* -------------------------------------------------------------------------- */

template <typename T>
__device__ __forceinline__ uint16_t wmma_f32_to_bits(float v);
template <>
__device__ __forceinline__ uint16_t wmma_f32_to_bits<gpu_f16>(float v)
{
	return gpu_f16_to_bits(gpu_f16_from_f32(v));
}
template <>
__device__ __forceinline__ uint16_t wmma_f32_to_bits<gpu_bf16>(float v)
{
	return gpu_bf16_to_bits(gpu_bf16_from_f32(v));
}

template <typename T>
__device__ __forceinline__ uint32_t wmma_pack2(float lo, float hi)
{
	return static_cast<uint32_t>(wmma_f32_to_bits<T>(lo)) |
	       (static_cast<uint32_t>(wmma_f32_to_bits<T>(hi)) << 16);
}

/* Store 16 packed elements (8 x u32) into an 8-byte aligned LDS row segment. */
template <typename T>
__device__ __forceinline__ void wmma_store_pk16(T *dst, const uint32_t (&pk)[8])
{
#pragma unroll
	for (uint32_t j = 0u; j < 4u; j++) {
		uint2 w;
		w.x = pk[2u * j];
		w.y = pk[2u * j + 1u];
		gpu_memcpy(dst + 4u * j, &w, sizeof(w));
	}
}

template <typename T>
__device__ __forceinline__ void wmma_store_f32x16(T *dst, const float (&v)[16])
{
	uint32_t pk[8];
#pragma unroll
	for (uint32_t j = 0u; j < 8u; j++)
		pk[j] = wmma_pack2<T>(v[2u * j], v[2u * j + 1u]);
	wmma_store_pk16<T>(dst, pk);
}

template <typename T>
__device__ __forceinline__ void wmma_zero16(T *dst)
{
	const uint32_t z[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
	wmma_store_pk16<T>(dst, z);
}

/* -------------------------------------------------------------------------- */
/* f16 / bf16 activation tile loader and K-step drivers                       */
/* -------------------------------------------------------------------------- */

/*
 * Cooperatively stage X[0 .. 64) x [k0, k0 + 32) (row stride K, FP32) into
 * sh_A[64][WMMA_LDS] as T = _Float16 | __bf16, zero-padding rows >= rows_valid
 * and columns >= K. X must already point at the first row of the tile.
 * Thread (row = tid >> 1, kh = tid & 1) owns four interleaved float4 chunks so
 * each load instruction covers 32 contiguous bytes of its row.
 */
template <typename T>
__device__ __forceinline__ void hip_wmma_load_a_tile(T           *sh_A,
						     const float *X,
						     uint32_t     rows_valid,
						     uint32_t     k0,
						     uint32_t     K,
						     uint32_t     tid)
{
	const uint32_t row    = tid >> 1;
	const uint32_t kh     = tid & 1u;
	const bool     row_ok = row < rows_valid;
	const bool     vec_ok = (K & 3u) == 0u;
	const float   *src    = X + static_cast<uint64_t>(row) * static_cast<uint64_t>(K);
	T             *dst    = sh_A + row * WMMA_LDS;

#pragma unroll
	for (uint32_t j = 0u; j < 4u; j++) {
		const uint32_t c  = 2u * j + kh;
		const uint32_t kk = k0 + 4u * c;
		float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
		if (row_ok && kk < K) {
			if (vec_ok) {
				const float4 f = *reinterpret_cast<const float4 *>(src + kk);
				v0 = f.x;
				v1 = f.y;
				v2 = f.z;
				v3 = f.w;
			} else {
				v0 = src[kk];
				if (kk + 1u < K)
					v1 = src[kk + 1u];
				if (kk + 2u < K)
					v2 = src[kk + 2u];
				if (kk + 3u < K)
					v3 = src[kk + 3u];
			}
		}
		uint2 w;
		w.x = wmma_pack2<T>(v0, v1);
		w.y = wmma_pack2<T>(v2, v3);
		gpu_memcpy(dst + 4u * c, &w, sizeof(w));
	}
}

/* One BK = 32 step (two k16 sub-steps) of the 64 x 64 tile: c[i][j] += A_i * B_j^T per wave. */
template <typename T>
__device__ __forceinline__ void hip_wmma_kstep(const T *sh_A,
					       const T *sh_B,
					       f32x8 (&c)[2][2],
					       uint32_t wave,
					       uint32_t lane)
{
	typedef typename WmmaVec<T>::type V;
	const uint32_t wm = wave >> 1;
	const uint32_t wn = wave & 1u;
#pragma unroll
	for (uint32_t ks = 0u; ks < 2u; ks++) {
		const V a0 = wmma_load_a_16x16<V, T>(sh_A, WMMA_LDS, wm * 32u,       ks * 16u, lane);
		const V a1 = wmma_load_a_16x16<V, T>(sh_A, WMMA_LDS, wm * 32u + 16u, ks * 16u, lane);
		const V b0 = wmma_load_b_16x16<V, T>(sh_B, WMMA_LDS, wn * 32u,       ks * 16u, lane);
		const V b1 = wmma_load_b_16x16<V, T>(sh_B, WMMA_LDS, wn * 32u + 16u, ks * 16u, lane);
		c[0][0] = wmma_step(a0, b0, c[0][0]);
		c[0][1] = wmma_step(a0, b1, c[0][1]);
		c[1][0] = wmma_step(a1, b0, c[1][0]);
		c[1][1] = wmma_step(a1, b1, c[1][1]);
	}
}

/* Dual-B K-step (grouped MoE gate + up share the A fragments). */
template <typename T>
__device__ __forceinline__ void hip_wmma_kstep2(const T *sh_A,
						const T *sh_Bg,
						const T *sh_Bu,
						f32x8 (&cg)[2][2],
						f32x8 (&cu)[2][2],
						uint32_t wave,
						uint32_t lane)
{
	typedef typename WmmaVec<T>::type V;
	const uint32_t wm = wave >> 1;
	const uint32_t wn = wave & 1u;
#pragma unroll
	for (uint32_t ks = 0u; ks < 2u; ks++) {
		const V a0 = wmma_load_a_16x16<V, T>(sh_A,  WMMA_LDS, wm * 32u,       ks * 16u, lane);
		const V a1 = wmma_load_a_16x16<V, T>(sh_A,  WMMA_LDS, wm * 32u + 16u, ks * 16u, lane);
		const V g0 = wmma_load_b_16x16<V, T>(sh_Bg, WMMA_LDS, wn * 32u,       ks * 16u, lane);
		const V g1 = wmma_load_b_16x16<V, T>(sh_Bg, WMMA_LDS, wn * 32u + 16u, ks * 16u, lane);
		const V u0 = wmma_load_b_16x16<V, T>(sh_Bu, WMMA_LDS, wn * 32u,       ks * 16u, lane);
		const V u1 = wmma_load_b_16x16<V, T>(sh_Bu, WMMA_LDS, wn * 32u + 16u, ks * 16u, lane);
		cg[0][0] = wmma_step(a0, g0, cg[0][0]);
		cg[0][1] = wmma_step(a0, g1, cg[0][1]);
		cg[1][0] = wmma_step(a1, g0, cg[1][0]);
		cg[1][1] = wmma_step(a1, g1, cg[1][1]);
		cu[0][0] = wmma_step(a0, u0, cu[0][0]);
		cu[0][1] = wmma_step(a0, u1, cu[0][1]);
		cu[1][0] = wmma_step(a1, u0, cu[1][0]);
		cu[1][1] = wmma_step(a1, u1, cu[1][1]);
	}
}

/* Named f16 / bf16 entry points (plain overloads for readability at call sites). */
__device__ __forceinline__ void hip_wmma_load_a_tile_f16(gpu_f16     *sh_A,
							 const float *X,
							 uint32_t     rows_valid,
							 uint32_t     k0,
							 uint32_t     K,
							 uint32_t     tid)
{
	hip_wmma_load_a_tile<gpu_f16>(sh_A, X, rows_valid, k0, K, tid);
}

__device__ __forceinline__ void hip_wmma_load_a_tile_bf16(gpu_bf16    *sh_A,
							  const float *X,
							  uint32_t     rows_valid,
							  uint32_t     k0,
							  uint32_t     K,
							  uint32_t     tid)
{
	hip_wmma_load_a_tile<gpu_bf16>(sh_A, X, rows_valid, k0, K, tid);
}

__device__ __forceinline__ void hip_wmma_kstep_f16(const gpu_f16 *sh_A,
						   const gpu_f16 *sh_B,
						   f32x8 (&c)[2][2],
						   uint32_t wave,
						   uint32_t lane)
{
	hip_wmma_kstep<gpu_f16>(sh_A, sh_B, c, wave, lane);
}

__device__ __forceinline__ void hip_wmma_kstep_bf16(const gpu_bf16 *sh_A,
						    const gpu_bf16 *sh_B,
						    f32x8 (&c)[2][2],
						    uint32_t wave,
						    uint32_t lane)
{
	hip_wmma_kstep<gpu_bf16>(sh_A, sh_B, c, wave, lane);
}

/* -------------------------------------------------------------------------- */
/* Epilogues (direct bounds-checked stores from accumulator registers)        */
/* -------------------------------------------------------------------------- */

/*
 * Y points at the tile's first output row (row stride ldy). Writes
 * Y[m][n] = acc[m][n] (+ bias[n]) for m < rows_valid and n < n_valid, where
 * n = n0 + wn * 32 + fj * 16 + col is the global output column.
 */
__device__ __forceinline__ void hip_wmma_epilogue_store(float       *Y,
							uint32_t     ldy,
							const float *bias,
							uint32_t     has_bias,
							const f32x8 (&c)[2][2],
							uint32_t     rows_valid,
							uint32_t     n0,
							uint32_t     n_valid,
							uint32_t     wave,
							uint32_t     lane,
							float        out_scale = 1.0f)
{
	const uint32_t wm = wave >> 1;
	const uint32_t wn = wave & 1u;
#pragma unroll
	for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
		for (uint32_t fj = 0u; fj < 2u; fj++) {
			wmma_store_c_16x16(Y, ldy, wm * 32u + fi * 16u, n0 + wn * 32u + fj * 16u,
					   rows_valid, n_valid,
					   (has_bias != 0u) ? bias : nullptr, c[fi][fj], lane, out_scale);
		}
	}
}

/* Fused SwiGLU epilogue: Out[m][n] = silu(gate[m][n] * g_scale) * (up[m][n] * u_scale) (grouped MoE gate + up). */
__device__ __forceinline__ void hip_wmma_epilogue_swiglu_store(float       *Out,
							       uint32_t     ldo,
							       const f32x8 (&cg)[2][2],
							       const f32x8 (&cu)[2][2],
							       uint32_t     rows_valid,
							       uint32_t     n0,
							       uint32_t     n_valid,
							       uint32_t     wave,
							       uint32_t     lane,
							       float        g_scale = 1.0f,
							       float        u_scale = 1.0f)
{
	const uint32_t wm = wave >> 1;
	const uint32_t wn = wave & 1u;
#pragma unroll
	for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
		for (uint32_t fj = 0u; fj < 2u; fj++) {
#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const uint32_t col = n0 + wn * 32u + fj * 16u + wmma_c_col(lane, e);
				const uint32_t row = wm * 32u + fi * 16u + wmma_c_row(lane, e);
				if (col < n_valid && row < rows_valid) {
					const float g = cg[fi][fj][e] * g_scale;
					const float u = cu[fi][fj][e] * u_scale;
					Out[static_cast<uint64_t>(row) * ldo + col] = silu_f32(g) * u;
				}
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Block-level GEMM drivers (per-format weight tile loaders are passed in)    */
/* -------------------------------------------------------------------------- */

/*
 * One 64 x 64 tile K loop of X . B^T over staged LDS tiles (same A / load_b contract as
 * hip_wmma_gemm_block_lds), then epi(c, wave, lane) consumes the raw 2 x 2 accumulator fragments.
 * Contains barriers; early returns must be block-uniform and precede the call.
 */
template <typename T, typename BLoad, typename Epi>
__device__ __forceinline__ void hip_wmma_gemm_block_lds_epi(T           *sh_A,
							    T           *sh_B,
							    const float *X,
							    uint32_t     rows_valid,
							    uint32_t     K,
							    const BLoad &load_b,
							    const Epi   &epi)
{
	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;

	f32x8 c[2][2];
#pragma unroll
	for (uint32_t i = 0u; i < 2u; i++) {
#pragma unroll
		for (uint32_t j = 0u; j < 2u; j++)
			c[i][j] = wmma_zero_acc();
	}

	for (uint32_t k0 = 0u; k0 < K; k0 += WMMA_BK) {
		hip_wmma_load_a_tile<T>(sh_A, X, rows_valid, k0, K, tid);
		load_b(sh_B, k0, tid);
		__syncthreads();
		hip_wmma_kstep<T>(sh_A, sh_B, c, wave, lane);
		__syncthreads();
	}
	epi(c, wave, lane);
}

/*
 * One 64 x 64 output tile of Y = X . B^T (+ bias[n]), executed by all 128 threads of a block
 * (contains barriers; early returns must be block-uniform and precede the call).
 *   X          first row of the tile's activations (row stride K, FP32); rows_valid <= 64
 *   load_b     callable (T *sh_B, uint32_t k0, uint32_t tid) staging B[n0 .. n0 + 64) x
 *              [k0, k0 + 32) as T into sh_B[64][WMMA_LDS], zero-padded past n_valid / K
 *   Y          first output row of the tile (row stride ldy); n0 / n_valid are global columns
 */
template <typename T, typename BLoad>
__device__ __forceinline__ void hip_wmma_gemm_block_lds(T           *sh_A,
							T           *sh_B,
							const float *X,
							uint32_t     rows_valid,
							uint32_t     K,
							float       *Y,
							uint32_t     ldy,
							const float *bias,
							uint32_t     has_bias,
							uint32_t     n0,
							uint32_t     n_valid,
							const BLoad &load_b,
							float        out_scale = 1.0f)
{
	hip_wmma_gemm_block_lds_epi<T>(
		sh_A, sh_B, X, rows_valid, K, load_b,
		[&](const f32x8 (&c)[2][2], uint32_t wave, uint32_t lane) {
			hip_wmma_epilogue_store(Y, ldy, bias, has_bias, c, rows_valid, n0, n_valid,
						wave, lane, out_scale);
		});
}

template <typename T, typename BLoad>
__device__ __forceinline__ void hip_wmma_gemm_block(const float *X,
						    uint32_t     rows_valid,
						    uint32_t     K,
						    float       *Y,
						    uint32_t     ldy,
						    const float *bias,
						    uint32_t     has_bias,
						    uint32_t     n0,
						    uint32_t     n_valid,
						    const BLoad &load_b,
						    float        out_scale = 1.0f)
{
	__shared__ T sh_A[WMMA_BM * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ T sh_B[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	hip_wmma_gemm_block_lds<T>(sh_A, sh_B, X, rows_valid, K, Y, ldy,
				   bias, has_bias, n0, n_valid, load_b, out_scale);
}

/* As hip_wmma_gemm_block, with a caller epilogue: epi(c, wave, lane) consumes the raw accumulators. */
template <typename T, typename BLoad, typename Epi>
__device__ __forceinline__ void hip_wmma_gemm_block_epi(const float *X,
							uint32_t     rows_valid,
							uint32_t     K,
							const BLoad &load_b,
							const Epi   &epi)
{
	__shared__ T sh_A[WMMA_BM * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ T sh_B[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	hip_wmma_gemm_block_lds_epi<T>(sh_A, sh_B, X, rows_valid, K, load_b, epi);
}

/*
 * Grouped-MoE gate + up tile: Out = silu(X . Bg^T) * (X . Bu^T) for one 64 x 64 tile; the
 * activation tile is shared by both weight operands. load_g / load_u stage the gate and up
 * weight tiles like hip_wmma_gemm_block's load_b.
 */
/* Shared dual-B K-loop accumulating cg = X . Bg^T and cu = X . Bu^T over one 64 x 64 tile. */
template <typename T, typename GLoad, typename ULoad>
__device__ __forceinline__ void hip_wmma_gemm2_accum_lds(T           *sh_A,
							 T           *sh_Bg,
							 T           *sh_Bu,
							 const float *X,
							 uint32_t     rows_valid,
							 uint32_t     K,
							 const GLoad &load_g,
							 const ULoad &load_u,
							 f32x8      (&cg)[2][2],
							 f32x8      (&cu)[2][2],
							 uint32_t     tid,
							 uint32_t     wave,
							 uint32_t     lane)
{
#pragma unroll
	for (uint32_t i = 0u; i < 2u; i++) {
#pragma unroll
		for (uint32_t j = 0u; j < 2u; j++) {
			cg[i][j] = wmma_zero_acc();
			cu[i][j] = wmma_zero_acc();
		}
	}

	for (uint32_t k0 = 0u; k0 < K; k0 += WMMA_BK) {
		hip_wmma_load_a_tile<T>(sh_A, X, rows_valid, k0, K, tid);
		load_g(sh_Bg, k0, tid);
		load_u(sh_Bu, k0, tid);
		__syncthreads();
		hip_wmma_kstep2<T>(sh_A, sh_Bg, sh_Bu, cg, cu, wave, lane);
		__syncthreads();
	}
}

template <typename T, typename GLoad, typename ULoad>
__device__ __forceinline__ void hip_wmma_gemm2_swiglu_block_lds(T           *sh_A,
								T           *sh_Bg,
								T           *sh_Bu,
								const float *X,
								uint32_t     rows_valid,
								uint32_t     K,
								float       *Out,
								uint32_t     ldo,
								uint32_t     n0,
								uint32_t     n_valid,
								const GLoad &load_g,
								const ULoad &load_u,
								float        g_scale = 1.0f,
								float        u_scale = 1.0f)
{
	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;

	f32x8 cg[2][2];
	f32x8 cu[2][2];
	hip_wmma_gemm2_accum_lds<T>(sh_A, sh_Bg, sh_Bu, X, rows_valid, K, load_g, load_u,
				    cg, cu, tid, wave, lane);
	hip_wmma_epilogue_swiglu_store(Out, ldo, cg, cu, rows_valid, n0, n_valid, wave, lane,
				       g_scale, u_scale);
}

template <typename T, typename GLoad, typename ULoad>
__device__ __forceinline__ void hip_wmma_gemm2_swiglu_block(const float *X,
							    uint32_t     rows_valid,
							    uint32_t     K,
							    float       *Out,
							    uint32_t     ldo,
							    uint32_t     n0,
							    uint32_t     n_valid,
							    const GLoad &load_g,
							    const ULoad &load_u,
							    float        g_scale = 1.0f,
							    float        u_scale = 1.0f)
{
	__shared__ T sh_A[WMMA_BM * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ T sh_Bg[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ T sh_Bu[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	hip_wmma_gemm2_swiglu_block_lds<T>(sh_A, sh_Bg, sh_Bu, X, rows_valid, K, Out, ldo,
					   n0, n_valid, load_g, load_u, g_scale, u_scale);
}

/*
 * Grouped-MoE gate + up dual-store tile: OutG = X . Bg^T, OutU = X . Bu^T for one 64 x 64
 * tile (used by formats whose output rotation spans > 64 columns and applies SwiGLU in a
 * follow-up epilogue). Activation tile sh_A is shared by both weight operands.
 */
template <typename T, typename GLoad, typename ULoad>
__device__ __forceinline__ void hip_wmma_gemm2_dual_block_lds(T           *sh_A,
							      T           *sh_Bg,
							      T           *sh_Bu,
							      const float *X,
							      uint32_t     rows_valid,
							      uint32_t     K,
							      float       *OutG,
							      float       *OutU,
							      uint32_t     ldo,
							      uint32_t     n0,
							      uint32_t     n_valid,
							      const GLoad &load_g,
							      const ULoad &load_u)
{
	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;

	f32x8 cg[2][2];
	f32x8 cu[2][2];
	hip_wmma_gemm2_accum_lds<T>(sh_A, sh_Bg, sh_Bu, X, rows_valid, K, load_g, load_u,
				    cg, cu, tid, wave, lane);
	hip_wmma_epilogue_store(OutG, ldo, nullptr, 0u, cg, rows_valid, n0, n_valid, wave, lane);
	hip_wmma_epilogue_store(OutU, ldo, nullptr, 0u, cu, rows_valid, n0, n_valid, wave, lane);
}

template <typename T, typename GLoad, typename ULoad>
__device__ __forceinline__ void hip_wmma_gemm2_dual_block(const float *X,
							  uint32_t     rows_valid,
							  uint32_t     K,
							  float       *OutG,
							  float       *OutU,
							  uint32_t     ldo,
							  uint32_t     n0,
							  uint32_t     n_valid,
							  const GLoad &load_g,
							  const ULoad &load_u)
{
	__shared__ T sh_A[WMMA_BM * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ T sh_Bg[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ T sh_Bu[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	hip_wmma_gemm2_dual_block_lds<T>(sh_A, sh_Bg, sh_Bu, X, rows_valid, K,
					 OutG, OutU, ldo, n0, n_valid, load_g, load_u);
}

/* -------------------------------------------------------------------------- */
/* OCP FP8 E4M3FN activation encoder + FP8 operand helpers                    */
/* -------------------------------------------------------------------------- */

/*
 * Branchless FP32 -> OCP FP8 E4M3FN (bias 7, max +/-448, no infinities).
 * Round-to-nearest-even; magnitudes that round past 448 (including +/-inf)
 * saturate to 0x7E / 0xFE, so finite inputs never encode NaN. NaN inputs
 * propagate as 0x7F / 0xFF.
 */
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float v)
{
	const uint32_t u    = __float_as_uint(v);
	const uint32_t sign = (u >> 24) & 0x80u;
	const uint32_t a    = u & 0x7FFFFFFFu;

	/* |v| < 2^-6: subnormal grid with spacing 2^-9 (a result of 8 is the minimum normal 0x08). */
	const uint32_t sub = static_cast<uint32_t>(rintf(fminf(__uint_as_float(a), 1.0f) * 512.0f));
	/* |v| >= 2^-6: round the 20 dropped mantissa bits to nearest-even, rebias exponent 127 -> 7. */
	const uint32_t rnd = a + 0x7FFFFu + ((a >> 20) & 1u);
	const uint32_t nrm = (rnd - 0x3C000000u) >> 20;

	uint32_t code = (a < 0x3C800000u) ? sub : nrm;
	code          = (code > 0x7Eu) ? 0x7Eu : code;
	code          = (a > 0x7F800000u) ? 0x7Fu : code;
	return static_cast<uint8_t>(sign | code);
}

#if CINDER_HAS_NATIVE_FP8_WMMA
/*
 * Clamp finite/infinite values to [-448, 448] while preserving NaN (both comparisons are
 * false for NaN), so hardware v_cvt_pk_fp8_f32 saturates finite overflow to 0x7E / 0xFE
 * instead of encoding NaN (0x7F / 0xFF).
 */
__device__ __forceinline__ float fp8_e4m3fn_clamp(float v)
{
	if (v > 448.0f)
		return 448.0f;
	if (v < -448.0f)
		return -448.0f;
	return v;
}

/* Pack 4 FP32 values into 4 little-endian OCP FP8 E4M3FN bytes via gfx1201 v_cvt_pk_fp8_f32. */
__device__ __forceinline__ uint32_t f32x4_to_fp8_e4m3fn_pk(float v0, float v1, float v2, float v3)
{
	int pk = __builtin_amdgcn_cvt_pk_fp8_f32(fp8_e4m3fn_clamp(v0), fp8_e4m3fn_clamp(v1), 0, false);
	pk     = __builtin_amdgcn_cvt_pk_fp8_f32(fp8_e4m3fn_clamp(v2), fp8_e4m3fn_clamp(v3), pk, true);
	return static_cast<uint32_t>(pk);
}

/* One BK = 32 step of FP8 x FP8 WMMA: c[i][j] += A_i * B_j^T (operands are E4M3FN bytes). */
__device__ __forceinline__ void hip_wmma_kstep_fp8(const uint8_t *sh_A8,
						   const uint8_t *sh_B8,
						   f32x8 (&c)[2][2],
						   uint32_t wave,
						   uint32_t lane)
{
	const uint32_t wm = wave >> 1;
	const uint32_t wn = wave & 1u;
#pragma unroll
	for (uint32_t ks = 0u; ks < 2u; ks++) {
		const i32x2 a0 = wmma_load_fp8_16x16(sh_A8, WMMA_LDS, wm * 32u,       ks * 16u, lane);
		const i32x2 a1 = wmma_load_fp8_16x16(sh_A8, WMMA_LDS, wm * 32u + 16u, ks * 16u, lane);
		const i32x2 b0 = wmma_load_fp8_16x16(sh_B8, WMMA_LDS, wn * 32u,       ks * 16u, lane);
		const i32x2 b1 = wmma_load_fp8_16x16(sh_B8, WMMA_LDS, wn * 32u + 16u, ks * 16u, lane);
		c[0][0] = wmma_step_fp8_fp8(a0, b0, c[0][0]);
		c[0][1] = wmma_step_fp8_fp8(a0, b1, c[0][1]);
		c[1][0] = wmma_step_fp8_fp8(a1, b0, c[1][0]);
		c[1][1] = wmma_step_fp8_fp8(a1, b1, c[1][1]);
	}
}

/* Dual-B FP8 K-step (grouped MoE gate + up share the A fragments). */
__device__ __forceinline__ void hip_wmma_kstep2_fp8(const uint8_t *sh_A8,
						    const uint8_t *sh_Bg8,
						    const uint8_t *sh_Bu8,
						    f32x8 (&cg)[2][2],
						    f32x8 (&cu)[2][2],
						    uint32_t wave,
						    uint32_t lane)
{
	const uint32_t wm = wave >> 1;
	const uint32_t wn = wave & 1u;
#pragma unroll
	for (uint32_t ks = 0u; ks < 2u; ks++) {
		const i32x2 a0 = wmma_load_fp8_16x16(sh_A8,  WMMA_LDS, wm * 32u,       ks * 16u, lane);
		const i32x2 a1 = wmma_load_fp8_16x16(sh_A8,  WMMA_LDS, wm * 32u + 16u, ks * 16u, lane);
		const i32x2 g0 = wmma_load_fp8_16x16(sh_Bg8, WMMA_LDS, wn * 32u,       ks * 16u, lane);
		const i32x2 g1 = wmma_load_fp8_16x16(sh_Bg8, WMMA_LDS, wn * 32u + 16u, ks * 16u, lane);
		const i32x2 u0 = wmma_load_fp8_16x16(sh_Bu8, WMMA_LDS, wn * 32u,       ks * 16u, lane);
		const i32x2 u1 = wmma_load_fp8_16x16(sh_Bu8, WMMA_LDS, wn * 32u + 16u, ks * 16u, lane);
		cg[0][0] = wmma_step_fp8_fp8(a0, g0, cg[0][0]);
		cg[0][1] = wmma_step_fp8_fp8(a0, g1, cg[0][1]);
		cg[1][0] = wmma_step_fp8_fp8(a1, g0, cg[1][0]);
		cg[1][1] = wmma_step_fp8_fp8(a1, g1, cg[1][1]);
		cu[0][0] = wmma_step_fp8_fp8(a0, u0, cu[0][0]);
		cu[0][1] = wmma_step_fp8_fp8(a0, u1, cu[0][1]);
		cu[1][0] = wmma_step_fp8_fp8(a1, u0, cu[1][0]);
		cu[1][1] = wmma_step_fp8_fp8(a1, u1, cu[1][1]);
	}
}

/*
 * Per-row absolute maximum partials of X[0 .. 64) x [k_begin, k_end) (row stride K, FP32;
 * rows >= rows_valid yield 0). Two threads per row (row = tid >> 1) each reduce half of the
 * row segment into sh_part[tid]; the caller combines sh_part[2 * row] and sh_part[2 * row + 1]
 * after __syncthreads().
 */
__device__ __forceinline__ void hip_wmma_row_amax_partial(float       *sh_part,
							  const float *X,
							  uint32_t     rows_valid,
							  uint32_t     k_begin,
							  uint32_t     k_end,
							  uint32_t     K,
							  uint32_t     tid)
{
	const uint32_t row  = tid >> 1;
	const uint32_t half = tid & 1u;
	float          amax = 0.0f;
	if (row < rows_valid) {
		const float   *src   = X + static_cast<uint64_t>(row) * static_cast<uint64_t>(K);
		const uint32_t len   = (k_end > k_begin) ? (k_end - k_begin) : 0u;
		const uint32_t mid   = k_begin + ((len >> 1) & ~3u);
		const uint32_t lo    = (half == 0u) ? k_begin : mid;
		const uint32_t hi    = (half == 0u) ? mid : k_end;
		const bool     align = (((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) && (((K | lo) & 3u) == 0u));
		if (align) {
			uint32_t k = lo;
			for (; k + 4u <= hi; k += 4u) {
				const float4 f = *reinterpret_cast<const float4 *>(src + k);
				amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)),
							 fmaxf(fabsf(f.z), fabsf(f.w))));
			}
			for (; k < hi; k++)
				amax = fmaxf(amax, fabsf(src[k]));
		} else {
			for (uint32_t k = lo; k < hi; k++)
				amax = fmaxf(amax, fabsf(src[k]));
		}
	}
	sh_part[tid] = amax;
}

/*
 * Stage X[0 .. 64) x [k0, k0 + 32) * inv_sx[row] as E4M3FN bytes into sh_A8[64][WMMA_LDS];
 * elements with k >= k_end (end of the current scale block or of K) and rows >= rows_valid are
 * zero. Thread (row = tid >> 1, kh = tid & 1) packs 16 contiguous bytes.
 */
__device__ __forceinline__ void hip_wmma_pack_a_tile_fp8(uint8_t     *sh_A8,
							 const float *X,
							 const float *inv_sx,
							 uint32_t     rows_valid,
							 uint32_t     k0,
							 uint32_t     k_end,
							 uint32_t     K,
							 uint32_t     tid)
{
	const uint32_t row   = tid >> 1;
	const uint32_t kh    = tid & 1u;
	uint8_t       *dst   = sh_A8 + row * WMMA_LDS + kh * 16u;
	uint32_t       pk[4] = {0u, 0u, 0u, 0u};
	if (row < rows_valid) {
		const float   *src   = X + static_cast<uint64_t>(row) * static_cast<uint64_t>(K);
		const float    inv   = inv_sx[row];
		const uint32_t kb    = k0 + kh * 16u;
		const bool     align = (((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) && (((K | kb) & 3u) == 0u));
#pragma unroll
		for (uint32_t q = 0u; q < 4u; q++) {
			const uint32_t k = kb + q * 4u;
			if (k + 4u <= k_end && align) {
				const float4 f = *reinterpret_cast<const float4 *>(src + k);
				pk[q] = f32x4_to_fp8_e4m3fn_pk(f.x * inv, f.y * inv, f.z * inv, f.w * inv);
			} else if (k < k_end) {
				const float v0 = src[k] * inv;
				const float v1 = (k + 1u < k_end) ? (src[k + 1u] * inv) : 0.0f;
				const float v2 = (k + 2u < k_end) ? (src[k + 2u] * inv) : 0.0f;
				const float v3 = (k + 3u < k_end) ? (src[k + 3u] * inv) : 0.0f;
				pk[q] = f32x4_to_fp8_e4m3fn_pk(v0, v1, v2, v3);
			}
		}
	}
	gpu_memcpy(dst, pk, sizeof(pk));
}

/*
 * Single-pass staging of one 128-K scale block X[0 .. 64) x [kb0, kb1) (kb1 - kb0 <= 128) into
 * four 64 x 32 FP8 LDS sub-tiles sh_A8[0..3][64 * WMMA_LDS] and per-row dynamic scales sh_sx[64]:
 *   - Each wave32 assigns 8 lanes (k_lane = lane & 7) per row, stepping 4 rows per iteration across
 *     4 iterations (16 rows per wave x 4 waves = 64 rows).
 *   - Each lane loads 4 coalesced float4s (s = 0..3 at kb0 + s * 32 + k_lane * 4) into registers,
 *     computes row amax across its 8-lane group with 3 wave32_shfl_xor steps (zero LDS, zero
 *     barriers), writes sh_sx[row], and packs all 4 sub-tiles via hardware v_cvt_pk_fp8_f32.
 * Caller must __syncthreads() before reading sh_A8 or sh_sx across waves.
 */
__device__ __forceinline__ void hip_wmma_stage_a_block128_fp8(uint8_t      sh_A8[4][WMMA_BM * WMMA_LDS],
							      float       *sh_sx,
							      const float *X,
							      uint32_t     rows_valid,
							      uint32_t     kb0,
							      uint32_t     kb1,
							      uint32_t     K,
							      uint32_t     wave,
							      uint32_t     lane)
{
	const uint32_t k_lane = lane & 7u;
	const uint32_t r_sub  = lane >> 3;
	const bool     align  = (((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) && (((K | kb0) & 3u) == 0u));

#pragma unroll
	for (uint32_t ri = 0u; ri < 4u; ri++) {
		const uint32_t row = wave * 16u + ri * 4u + r_sub;
		float4         fv[4];
		float          amax = 0.0f;
		if (row < rows_valid) {
			const float *src = X + static_cast<uint64_t>(row) * static_cast<uint64_t>(K);
#pragma unroll
			for (uint32_t s = 0u; s < 4u; s++) {
				const uint32_t k = kb0 + s * WMMA_BK + k_lane * 4u;
				if (k + 4u <= kb1 && align) {
					fv[s] = *reinterpret_cast<const float4 *>(src + k);
				} else {
					fv[s].x = (k + 0u < kb1) ? src[k + 0u] : 0.0f;
					fv[s].y = (k + 1u < kb1) ? src[k + 1u] : 0.0f;
					fv[s].z = (k + 2u < kb1) ? src[k + 2u] : 0.0f;
					fv[s].w = (k + 3u < kb1) ? src[k + 3u] : 0.0f;
				}
				amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fv[s].x), fabsf(fv[s].y)),
							 fmaxf(fabsf(fv[s].z), fabsf(fv[s].w))));
			}
		} else {
#pragma unroll
			for (uint32_t s = 0u; s < 4u; s++)
				fv[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
		}
		amax = fmaxf(amax, wave32_shfl_xor(amax, 1));
		amax = fmaxf(amax, wave32_shfl_xor(amax, 2));
		amax = fmaxf(amax, wave32_shfl_xor(amax, 4));
		if (k_lane == 0u)
			sh_sx[row] = amax / 448.0f;
		const float inv = (amax >= 1.0e-30f) ? (448.0f / amax) : 0.0f;
#pragma unroll
		for (uint32_t s = 0u; s < 4u; s++) {
			const uint32_t pk = f32x4_to_fp8_e4m3fn_pk(fv[s].x * inv, fv[s].y * inv,
								   fv[s].z * inv, fv[s].w * inv);
			gpu_memcpy(sh_A8[s] + row * WMMA_LDS + k_lane * 4u, &pk, sizeof(pk));
		}
	}
}
#endif /* CINDER_HAS_NATIVE_FP8_WMMA */


#if CINDER_HAS_NATIVE_I8_WMMA
/* -------------------------------------------------------------------------- */
/* RDNA 4 INT8 WMMA (v_wmma_i32_16x16x16_iu8, 383 TOPS) W4A8 prefill helpers  */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ uint32_t f32x4_to_i8_pk_and_sum(float v0, float v1, float v2, float v3,
							   float inv, int32_t &qsum_out)
{
	const int32_t q0 = static_cast<int32_t>(fminf(fmaxf(rintf(v0 * inv), -127.0f), 127.0f));
	const int32_t q1 = static_cast<int32_t>(fminf(fmaxf(rintf(v1 * inv), -127.0f), 127.0f));
	const int32_t q2 = static_cast<int32_t>(fminf(fmaxf(rintf(v2 * inv), -127.0f), 127.0f));
	const int32_t q3 = static_cast<int32_t>(fminf(fmaxf(rintf(v3 * inv), -127.0f), 127.0f));
	qsum_out = q0 + q1 + q2 + q3;
	return (static_cast<uint32_t>(q0 & 0xFF)) |
	       (static_cast<uint32_t>(q1 & 0xFF) << 8) |
	       (static_cast<uint32_t>(q2 & 0xFF) << 16) |
	       (static_cast<uint32_t>(q3 & 0xFF) << 24);
}

/*
 * Stage one 64 x 32 activation tile X[0..64) x [k0, k0+32) into symmetric signed INT8 LDS
 * sh_A[64][WMMA_I8_LDS], writing per-row step scales sh_a_sc[row] and optionally accumulating
 * exact quantized row sums sh_a_sum[row] += a_sc * sum_k q_a[row, k].
 */
__device__ __forceinline__ void hip_wmma_stage_a_tile32_i8(int8_t      *sh_A,
							   float       *sh_a_sc,
							   float       *sh_a_sum,
							   const float *X,
							   uint32_t     rows_valid,
							   uint32_t     k0,
							   uint32_t     K,
							   uint32_t     wave,
							   uint32_t     lane)
{
	const uint32_t k_lane = lane & 7u;
	const uint32_t r_sub  = lane >> 3;
	const uint32_t k      = k0 + k_lane * 4u;
	const bool     align  = (((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) && (((K | k0) & 3u) == 0u));

#pragma unroll
	for (uint32_t ri = 0u; ri < 4u; ri++) {
		const uint32_t row = wave * 16u + ri * 4u + r_sub;
		float4         fv  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
		if (row < rows_valid && k < K) {
			const float *src = X + static_cast<uint64_t>(row) * static_cast<uint64_t>(K);
			if (k + 4u <= K && align) {
				fv = *reinterpret_cast<const float4 *>(src + k);
			} else {
				fv.x = src[k];
				fv.y = (k + 1u < K) ? src[k + 1u] : 0.0f;
				fv.z = (k + 2u < K) ? src[k + 2u] : 0.0f;
				fv.w = (k + 3u < K) ? src[k + 3u] : 0.0f;
			}
		}
		float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
		amax = fmaxf(amax, wave32_shfl_xor(amax, 1));
		amax = fmaxf(amax, wave32_shfl_xor(amax, 2));
		amax = fmaxf(amax, wave32_shfl_xor(amax, 4));
		const float sc  = amax * (1.0f / 127.0f);
		const float inv = (amax >= 1.0e-30f) ? (127.0f / amax) : 0.0f;
		int32_t qsum = 0;
		const uint32_t pk = f32x4_to_i8_pk_and_sum(fv.x, fv.y, fv.z, fv.w, inv, qsum);
		__builtin_memcpy(sh_A + row * WMMA_I8_LDS + k_lane * 4u, &pk, sizeof(pk));
		if (sh_a_sum != nullptr) {
			float fs = static_cast<float>(qsum);
			fs += wave32_shfl_xor(fs, 1);
			fs += wave32_shfl_xor(fs, 2);
			fs += wave32_shfl_xor(fs, 4);
			if (k_lane == 0u) {
				sh_a_sc[row]  = sc;
				sh_a_sum[row] = fmaf(fs, sc, sh_a_sum[row]);
			}
		} else if (k_lane == 0u) {
			sh_a_sc[row] = sc;
		}
	}
}

/* 32-deep INT8 WMMA K-step (two 16x16x16 i8 WMMAs), scaling int32 partials by sh_a_sc[row] (and optional sh_b_sc[col]). */
__device__ __forceinline__ void hip_wmma_kstep_i8(const int8_t *sh_A,
						  const int8_t *sh_B,
						  const float  *sh_a_sc,
						  const float  *sh_b_sc,
						  f32x8 (&c)[2][2],
						  uint32_t      wave,
						  uint32_t      lane)
{
	const uint32_t wm = wave >> 1;
	const uint32_t wn = wave & 1u;
	const uint32_t col_in_frag = wmma_c_col(lane);
#pragma unroll
	for (uint32_t fi = 0u; fi < 2u; fi++) {
		const uint32_t rbase = wm * 32u + fi * 16u;
		const i32x2    a0    = wmma_load_i8_16x16(sh_A, WMMA_I8_LDS, rbase, 0u,  lane);
		const i32x2    a1    = wmma_load_i8_16x16(sh_A, WMMA_I8_LDS, rbase, 16u, lane);
#pragma unroll
		for (uint32_t fj = 0u; fj < 2u; fj++) {
			const uint32_t cbase = wn * 32u + fj * 16u;
			const i32x2    b0    = wmma_load_i8_16x16(sh_B, WMMA_I8_LDS, cbase, 0u,  lane);
			const i32x2    b1    = wmma_load_i8_16x16(sh_B, WMMA_I8_LDS, cbase, 16u, lane);
			i32x8          ct    = wmma_step_i8(a0, b0, wmma_zero_acc_i32());
			ct                   = wmma_step_i8(a1, b1, ct);
			const float    bsc   = (sh_b_sc != nullptr) ? sh_b_sc[cbase + col_in_frag] : 1.0f;
#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const uint32_t row = rbase + wmma_c_row(lane, e);
				c[fi][fj][e] = fmaf(static_cast<float>(ct[e]), sh_a_sc[row] * bsc, c[fi][fj][e]);
			}
		}
	}
}

/*
 * Full 64 x 64 INT8 WMMA GEMM block driver with per-32-K activation quantization and
 * exact quantized row-sum tracking (for FITQ zero-error centre correction), over caller-provided LDS:
 * sh_A / sh_B are [64][WMMA_I8_LDS] int8 tiles; sh_a_sc / sh_a_sum hold WMMA_BM floats each. A kernel
 * that runs several block drivers shares one set of arrays: a function-local __shared__ array is a
 * separate static allocation per template instantiation, so each extra driver would add its own LDS.
 * Epilogue callback signature: epi(const f32x8 (&c)[2][2], const float *a_sum, wave, lane);
 * a_sum is nullptr unless track_a_sum, because sh_a_sum is only initialised when it is tracked.
 */
template <typename LoadB, typename Epi>
__device__ __forceinline__ void hip_wmma_gemm_block_i8_lds(int8_t       *sh_A,
							   int8_t       *sh_B,
							   float        *sh_a_sc,
							   float        *sh_a_sum,
							   const float  *X,
							   uint32_t      rows_valid,
							   uint32_t      K,
							   bool          track_a_sum,
							   const LoadB  &load_b,
							   const Epi    &epi)
{
	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;
	if (track_a_sum && tid < WMMA_BM)
		sh_a_sum[tid] = 0.0f;
	if (track_a_sum)
		__syncthreads();

	f32x8 c[2][2] = {{wmma_zero_acc(), wmma_zero_acc()},
			 {wmma_zero_acc(), wmma_zero_acc()}};

	for (uint32_t k0 = 0u; k0 < K; k0 += WMMA_BK) {
		hip_wmma_stage_a_tile32_i8(sh_A, sh_a_sc, track_a_sum ? sh_a_sum : nullptr,
					   X, rows_valid, k0, K, wave, lane);
		load_b(sh_B, k0, tid);
		__syncthreads();
		hip_wmma_kstep_i8(sh_A, sh_B, sh_a_sc, nullptr, c, wave, lane);
		__syncthreads();
	}

	epi(c, track_a_sum ? sh_a_sum : nullptr, wave, lane);
}

/* hip_wmma_gemm_block_i8_lds over function-local LDS, for kernels that run a single block driver. */
template <typename LoadB, typename Epi>
__device__ __forceinline__ void hip_wmma_gemm_block_i8(const float *X,
						       uint32_t     rows_valid,
						       uint32_t     K,
						       bool         track_a_sum,
						       const LoadB &load_b,
						       const Epi   &epi)
{
	__shared__ int8_t sh_A[WMMA_BM * WMMA_I8_LDS] __attribute__((aligned(16)));
	__shared__ int8_t sh_B[WMMA_BN * WMMA_I8_LDS] __attribute__((aligned(16)));
	__shared__ float  sh_a_sc[WMMA_BM] __attribute__((aligned(16)));
	__shared__ float  sh_a_sum[WMMA_BM] __attribute__((aligned(16)));

	hip_wmma_gemm_block_i8_lds(sh_A, sh_B, sh_a_sc, sh_a_sum, X, rows_valid, K, track_a_sum,
				   load_b, epi);
}

/*
 * Dual 64 x 64 INT8 WMMA block driver sharing one A tile across gate and up B tiles, over caller-provided
 * LDS. Epilogue callback signature: epi(cg, cu, const float *a_sum, wave, lane); a_sum is nullptr unless
 * track_a_sum.
 */
template <typename LoadBg, typename LoadBu, typename Epi>
__device__ __forceinline__ void hip_wmma_gemm2_block_i8_lds(int8_t       *sh_A,
							    int8_t       *sh_Bg,
							    int8_t       *sh_Bu,
							    float        *sh_a_sc,
							    float        *sh_a_sum,
							    const float  *X,
							    uint32_t      rows_valid,
							    uint32_t      K,
							    bool          track_a_sum,
							    const LoadBg &load_bg,
							    const LoadBu &load_bu,
							    const Epi    &epi)
{
	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;
	if (track_a_sum && tid < WMMA_BM)
		sh_a_sum[tid] = 0.0f;
	if (track_a_sum)
		__syncthreads();

	f32x8 cg[2][2] = {{wmma_zero_acc(), wmma_zero_acc()},
			  {wmma_zero_acc(), wmma_zero_acc()}};
	f32x8 cu[2][2] = {{wmma_zero_acc(), wmma_zero_acc()},
			  {wmma_zero_acc(), wmma_zero_acc()}};

	for (uint32_t k0 = 0u; k0 < K; k0 += WMMA_BK) {
		hip_wmma_stage_a_tile32_i8(sh_A, sh_a_sc, track_a_sum ? sh_a_sum : nullptr,
					   X, rows_valid, k0, K, wave, lane);
		load_bg(sh_Bg, k0, tid);
		load_bu(sh_Bu, k0, tid);
		__syncthreads();
		hip_wmma_kstep_i8(sh_A, sh_Bg, sh_a_sc, nullptr, cg, wave, lane);
		hip_wmma_kstep_i8(sh_A, sh_Bu, sh_a_sc, nullptr, cu, wave, lane);
		__syncthreads();
	}

	epi(cg, cu, track_a_sum ? sh_a_sum : nullptr, wave, lane);
}
#endif /* CINDER_HAS_NATIVE_I8_WMMA */


/* -------------------------------------------------------------------------- */
/* L3-pinned deterministic split int32/int64 device-local atomic MoE combine  */
/*   Strictly uses __HIP_MEMORY_SCOPE_AGENT against hipMalloc GDDR6/L3 VRAM.  */
/*   Zero cross-PCIe / __HIP_MEMORY_SCOPE_SYSTEM atomics.                     */
/* -------------------------------------------------------------------------- */

static constexpr float    kHipMoeAccScale = 65536.0f;
static constexpr float    kHipMoeAccInv   = 1.0f / 65536.0f;
static constexpr float    kHipMoeFastLim8 = 268435440.0f; /* 8 * 268,435,440 < INT32_MAX */
static constexpr uint32_t kHipMoeOvfCap   = 262144u;      /* 4 MiB sparse overflow log */
/*
 * Largest |scaled| logged as a fixed-point int64 spill. An output column sums at most top_k spills, so its int64
 * total stays far below 2^63. Anything larger, and NaN / +-Inf, is logged as an unscaled float instead: casting
 * such a value to int64_t is undefined behaviour.
 */
static constexpr float    kHipMoeSpillLim = 0x1.0p50f;

/*
 * One overflow-log slot: val is the fixed-point int64 spill (0 in a float slot) and fp_val the unscaled weighted
 * value that does not fit the fixed-point range (0 in an int64 slot).
 */
struct alignas(16) HipMoeOvfEntry {
	int64_t  val;
	uint32_t off;
	float    fp_val;
};
static_assert(sizeof(HipMoeOvfEntry) == 16u, "HipMoeOvfEntry must be 16 bytes");

__device__ __forceinline__ float hip_moe_fast_lim(uint32_t top_k)
{
	return (top_k <= 8u)
		       ? kHipMoeFastLim8
		       : static_cast<float>((0x7fffffffu / (top_k > 1u ? top_k : 1u)) - 256u);
}

__device__ __forceinline__ void hip_moe_acc_add_i32_agent(int32_t        *acc_vram,
							  HipMoeOvfEntry *ovf_log,
							  uint32_t       *ovf_count,
							  uint32_t        off,
							  float           weighted_val,
							  float           fast_lim)
{
	const float scaled = weighted_val * kHipMoeAccScale;
	if (__builtin_expect(fabsf(scaled) <= fast_lim, 1)) {
		const int32_t q = static_cast<int32_t>(rintf(scaled));
#ifdef __CUDACC__
		atomicAdd(acc_vram + off, q);
#else
		__hip_atomic_fetch_add(acc_vram + off, q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
	} else {
#ifdef __CUDACC__
		const uint32_t slot = atomicAdd(ovf_count, 1u);
#else
		const uint32_t slot = __hip_atomic_fetch_add(
			ovf_count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
		if (slot < kHipMoeOvfCap) {
			HipMoeOvfEntry &e = ovf_log[slot];
			if (isfinite(scaled) && fabsf(scaled) <= kHipMoeSpillLim) {
				e.val    = static_cast<int64_t>(rintf(scaled));
				e.fp_val = 0.0f;
			} else {
				e.val    = 0;
				e.fp_val = weighted_val;
			}
			e.off = off;
		}
	}
}

#endif /* CINDER_HIP_WMMA_HIP */
