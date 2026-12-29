/*
 * Cinder: engine/kernels/quant_awq_gptq.hip
 *
 * Native zero-copy 2-4 plane AutoAWQ (gemm / gemv) and AutoGPTQ / GPTQModel
 * (4-bit & 8-bit, symmetric & asymmetric, gptq & gptq_v2, desc_act false & true)
 * HIP 7 kernels for AMD R9700 (gfx1201, Wave32):
 *   - plane 0: qweight (I32):
 *       * AwqGemm: OpaqueBlob [K, R/8]    (4-bit, AWQ order_map interleaved along R)
 *       * AwqGemv: RowMajor   [R, K/8]    (4-bit, sequential nibbles along K)
 *       * Gptq:    OpaqueBlob [K/pack, R] (4|8-bit, sequential along K; pack = 32/bits)
 *   - plane 1: scales (F16 | BF16 | F32):
 *       * AwqGemm / Gptq: OpaqueBlob [ng, R] (ng = K / group_size)
 *       * AwqGemv:        RowMajor   [R, ng]
 *   - plane 2 (optional, AWQ_GPTQ_FLAG_HAS_QZEROS): qzeros (I32):
 *       * AwqGemm: OpaqueBlob [ng, R/8]
 *       * AwqGemv: RowMajor   [R, ng/8]
 *       * Gptq:    OpaqueBlob [ng, R/pack] (+1 unmasked when AWQ_GPTQ_FLAG_ZERO_PLUS_ONE)
 *   - plane 2 or 3 (optional, AWQ_GPTQ_FLAG_HAS_GIDX, Gptq only): g_idx (I32) InputVec [K]
 *
 * Provides 6 extern "C" kernels:
 *   - matmul_awq_gptq_gemv
 *   - matmul_awq_gptq_wmma
 *   - moe_gate_up_swiglu_awq_gptq
 *   - moe_down_weighted_reduce_awq_gptq
 *   - moe_grouped_gate_up_swiglu_awq_gptq_wmma
 *   - moe_grouped_down_awq_gptq_wmma
 *
 * Hardware invariants:
 *   - Zero raw __shfl* calls (uses hip_common.hip wave32_sum).
 *   - Zero system-scope PCIe atomics.
 *   - Zero scratch spills across all kernels.
 */
#ifndef CINDER_QUANT_AWQ_GPTQ_HIP
#define CINDER_QUANT_AWQ_GPTQ_HIP

#include "hip/core/hip_common.hip"

static constexpr uint32_t AWQ_GPTQ_KIND_MASK         = 0x3u;
static constexpr uint32_t AWQ_GPTQ_KIND_AWQ_GEMM     = 0u;
static constexpr uint32_t AWQ_GPTQ_KIND_AWQ_GEMV     = 1u;
static constexpr uint32_t AWQ_GPTQ_KIND_GPTQ         = 2u;

static constexpr uint32_t AWQ_GPTQ_FLAG_HAS_QZEROS   = 1u << 2;
static constexpr uint32_t AWQ_GPTQ_FLAG_ZERO_PLUS_ONE = 1u << 3;
static constexpr uint32_t AWQ_GPTQ_FLAG_HAS_GIDX     = 1u << 4;

/* Inverse bit-shift for AutoAWQ GEMM order_map = [0, 2, 4, 6, 1, 3, 5, 7]:
 * {0, 16, 4, 20, 8, 24, 12, 28} == ((sub & 1u) << 4) | ((sub & 6u) << 1). */
__device__ __forceinline__ uint32_t awq_gemm_reverse_shift(uint32_t r)
{
	return ((r & 1u) << 4) | ((r & 6u) << 1);
}

/* -------------------------------------------------------------------------- */
/* Wave32 AWQ/GPTQ row dot product (valid in lane 0)                          */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ float dot_awq_gptq_wave32(const float    *x,
						     const uint32_t *qw,
						     const uint8_t  *sc,
						     const uint32_t *qz,
						     const int32_t  *g_idx,
						     uint32_t        K,
						     uint32_t        R_total,
						     uint32_t        r,
						     uint32_t        bits,
						     uint32_t        group_size,
						     uint32_t        scale_dtype,
						     uint32_t        flags,
						     uint32_t        w_row_bytes,
						     uint32_t        s_row_bytes,
						     uint32_t        z_row_bytes,
						     uint32_t        lane)
{
	const uint32_t kind     = flags & AWQ_GPTQ_KIND_MASK;
	const bool     has_qz   = (flags & AWQ_GPTQ_FLAG_HAS_QZEROS) != 0u;
	const bool     z_plus_1 = (flags & AWQ_GPTQ_FLAG_ZERO_PLUS_ONE) != 0u;
	const bool     has_gidx = (flags & AWQ_GPTQ_FLAG_HAS_GIDX) != 0u;
	float          acc      = 0.0f;

	if (kind == AWQ_GPTQ_KIND_AWQ_GEMM) {
		const uint64_t r_words = static_cast<uint64_t>(R_total >> 3);
		const uint64_t r64     = static_cast<uint64_t>(r);
		const uint64_t col     = r64 >> 3;
		const uint32_t shift   = awq_gemm_reverse_shift(r);
		uint32_t       prev_g  = 0xFFFFFFFFu;
		float          sc_val  = 0.0f;
		float          zf_val  = 8.0f;

		for (uint32_t k = lane; k < K; k += 32u) {
			const uint32_t g = k / group_size;
			if (g != prev_g) {
				prev_g = g;
				sc_val = read_plane_scalar_f32(
					sc, scale_dtype,
					static_cast<uint64_t>(g) * static_cast<uint64_t>(R_total) + r64);
				uint32_t z = 8u;
				if (has_qz) {
					const uint32_t zw = qz[static_cast<uint64_t>(g) * r_words + col];
					z                 = (zw >> shift) & 0xFu;
				}
				zf_val = static_cast<float>(z);
			}
			const uint32_t ww = qw[static_cast<uint64_t>(k) * r_words + col];
			const uint32_t q  = (ww >> shift) & 0xFu;
			const float    w  = (static_cast<float>(q) - zf_val) * sc_val;
			acc               = fmaf(x[k], w, acc);
		}
		return wave32_sum(acc);
	}

	if (kind == AWQ_GPTQ_KIND_AWQ_GEMV) {
		const uint64_t  r64    = static_cast<uint64_t>(r);
		const uint32_t *qw_row = reinterpret_cast<const uint32_t *>(
			reinterpret_cast<const uint8_t *>(qw) + r64 * static_cast<uint64_t>(w_row_bytes));
		const uint8_t  *sc_row = sc + r64 * static_cast<uint64_t>(s_row_bytes);
		const uint32_t *qz_row =
			has_qz ? reinterpret_cast<const uint32_t *>(
					 reinterpret_cast<const uint8_t *>(qz) +
					 r64 * static_cast<uint64_t>(z_row_bytes))
			       : nullptr;

		if ((group_size & 7u) == 0u) {
			const uint32_t n_words = K >> 3;
			uint32_t       prev_g  = 0xFFFFFFFFu;
			float          sc_val  = 0.0f;
			float          zf_val  = 8.0f;

			for (uint32_t i = lane; i < n_words; i += 32u) {
				const uint32_t word = qw_row[i];
				const uint32_t k0   = i << 3;
				const uint32_t g    = k0 / group_size;
				if (g != prev_g) {
					prev_g = g;
					sc_val = read_plane_scalar_f32(
						sc_row, scale_dtype, static_cast<uint64_t>(g));
					uint32_t z = 8u;
					if (has_qz) {
						const uint32_t zw = qz_row[g >> 3];
						z                 = (zw >> ((g & 7u) * 4u)) & 0xFu;
					}
					zf_val = static_cast<float>(z);
				}
				const float *xk = x + k0;
#pragma unroll
				for (uint32_t s = 0u; s < 8u; s++) {
					const uint32_t q = (word >> (s * 4u)) & 0xFu;
					const float    w = (static_cast<float>(q) - zf_val) * sc_val;
					acc              = fmaf(xk[s], w, acc);
				}
			}
		} else {
			uint32_t prev_g = 0xFFFFFFFFu;
			float    sc_val = 0.0f;
			float    zf_val = 8.0f;
			for (uint32_t k = lane; k < K; k += 32u) {
				const uint32_t g = k / group_size;
				if (g != prev_g) {
					prev_g = g;
					sc_val = read_plane_scalar_f32(
						sc_row, scale_dtype, static_cast<uint64_t>(g));
					uint32_t z = 8u;
					if (has_qz) {
						const uint32_t zw = qz_row[g >> 3];
						z                 = (zw >> ((g & 7u) * 4u)) & 0xFu;
					}
					zf_val = static_cast<float>(z);
				}
				const uint32_t q = (qw_row[k >> 3] >> ((k & 7u) * 4u)) & 0xFu;
				const float    w = (static_cast<float>(q) - zf_val) * sc_val;
				acc              = fmaf(x[k], w, acc);
			}
		}
		return wave32_sum(acc);
	}

	/* Gptq (4-bit or 8-bit) */
	const uint32_t ng     = K / group_size;
	const uint32_t pack   = (bits == 8u) ? 4u : 8u;
	const uint32_t mask   = (bits == 8u) ? 0xFFu : 0xFu;
	const uint32_t z_sym  = (bits == 8u) ? 128u : 8u;
	const uint64_t r64    = static_cast<uint64_t>(r);
	const uint64_t r_pack = has_qz ? static_cast<uint64_t>(R_total / pack) : 0ull;
	const uint64_t r_col  = r64 / pack;
	const uint32_t r_sh   = (r % pack) * bits;
	uint32_t       prev_g = 0xFFFFFFFFu;
	float          sc_val = 0.0f;
	float          zf_val = static_cast<float>(z_sym);

	for (uint32_t k = lane; k < K; k += 32u) {
		uint32_t g = 0u;
		if (has_gidx) {
			const int32_t gi = g_idx[k];
			if (gi < 0 || static_cast<uint32_t>(gi) >= ng)
				continue;
			g = static_cast<uint32_t>(gi);
		} else {
			g = k / group_size;
		}
		if (g != prev_g) {
			prev_g = g;
			sc_val = read_plane_scalar_f32(
				sc, scale_dtype,
				static_cast<uint64_t>(g) * static_cast<uint64_t>(R_total) + r64);
			uint32_t z = z_sym;
			if (has_qz) {
				const uint32_t zw    = qz[static_cast<uint64_t>(g) * r_pack + r_col];
				const uint32_t z_raw = (zw >> r_sh) & mask;
				z                    = z_plus_1 ? (z_raw + 1u) : z_raw;
			}
			zf_val = static_cast<float>(z);
		}
		const uint64_t kp = static_cast<uint64_t>(k / pack);
		const uint32_t ww = qw[kp * static_cast<uint64_t>(R_total) + r64];
		const uint32_t q  = (ww >> ((k % pack) * bits)) & mask;
		const float    w  = (static_cast<float>(q) - zf_val) * sc_val;
		acc               = fmaf(x[k], w, acc);
	}
	return wave32_sum(acc);
}

/* -------------------------------------------------------------------------- */
/* 1. matmul_awq_gptq_gemv: Wave32 dense GEMV (4 rows per workgroup)          */
/*    Grid: (ceil(R / 4), n_tokens, 1), Block: (128, 1, 1)                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_awq_gptq_gemv(
	const float    *X,
	const uint32_t *qweight,
	const uint8_t  *scales,
	const uint32_t *qzeros,
	const int32_t  *g_idx,
	const float    *bias,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        bits,
	uint32_t        group_size,
	uint32_t        scale_dtype,
	uint32_t        flags,
	uint32_t        w_row_bytes,
	uint32_t        s_row_bytes,
	uint32_t        z_row_bytes,
	uint32_t        has_bias)
{
	const uint32_t n_sg = blockDim.x >> 5;
	const uint32_t sg   = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t r    = blockIdx.x * n_sg + sg;
	const uint32_t t    = blockIdx.y;
	if (r >= R || t >= n_tokens)
		return;

	const float *xt = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const float dot = dot_awq_gptq_wave32(xt, qweight, scales, qzeros, g_idx, K, R, r, bits,
					      group_size, scale_dtype, flags, w_row_bytes,
					      s_row_bytes, z_row_bytes, lane);
	if (lane == 0u) {
		const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
		Y[static_cast<uint64_t>(t) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] =
			dot + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. Matrix-core (WMMA f16) tile decoder & matmul_awq_gptq_wmma              */
/*    Grid: (ceil(R / 64), ceil(n_tokens / 64), 1), Block: (128, 1, 1)        */
/* -------------------------------------------------------------------------- */

/*
 * Decode B[row_off + n0 .. row_off + n0 + 64) x [k0, k0 + 32) from native AWQ/GPTQ
 * into _Float16 LDS tile sh_B[64][WMMA_LDS]. Thread (row = tid >> 1, kh = tid & 1)
 * decodes 16 contiguous elements [k0 + 16 * kh, +16) of logical weight row ur = row_off + n0 + row
 * and writes packed pairs directly to LDS (zero stack arrays, zero scratch spills).
 */
__device__ __forceinline__ void awq_gptq_wmma_load_b_tile_f16(gpu_f16        *sh_B,
							      const uint32_t *qw,
							      const uint8_t  *sc,
							      const uint32_t *qz,
							      const int32_t  *g_idx,
							      uint32_t        K,
							      uint32_t        R_total,
							      uint32_t        bits,
							      uint32_t        group_size,
							      uint32_t        scale_dtype,
							      uint32_t        flags,
							      uint32_t        w_row_bytes,
							      uint32_t        s_row_bytes,
							      uint32_t        z_row_bytes,
							      uint32_t        row_off,
							      uint32_t        n0,
							      uint32_t        n_valid,
							      uint32_t        k0,
							      uint32_t        tid)
{
	const uint32_t row = tid >> 1;
	const uint32_t kh  = tid & 1u;
	gpu_f16       *dst = sh_B + row * WMMA_LDS + kh * 16u;
	const uint32_t n   = n0 + row;
	const uint32_t kb  = k0 + kh * 16u;
	if (n >= n_valid || kb >= K) {
		wmma_zero16<gpu_f16>(dst);
		return;
	}

	const uint32_t ur       = row_off + n;
	const uint64_t ur64     = static_cast<uint64_t>(ur);
	const uint32_t kind     = flags & AWQ_GPTQ_KIND_MASK;
	const bool     has_qz   = (flags & AWQ_GPTQ_FLAG_HAS_QZEROS) != 0u;
	const bool     z_plus_1 = (flags & AWQ_GPTQ_FLAG_ZERO_PLUS_ONE) != 0u;
	const bool     has_gidx = (flags & AWQ_GPTQ_FLAG_HAS_GIDX) != 0u;

	if (kind == AWQ_GPTQ_KIND_AWQ_GEMM) {
		const uint64_t r_words = static_cast<uint64_t>(R_total >> 3);
		const uint64_t col     = ur64 >> 3;
		const uint32_t shift   = awq_gemm_reverse_shift(ur);
		uint32_t       prev_g  = 0xFFFFFFFFu;
		float          sc_val  = 0.0f;
		float          zf_val  = 8.0f;

		for (uint32_t j = 0u; j < 8u; j++) {
			const uint32_t k0_e = kb + 2u * j;
			const uint32_t k1_e = k0_e + 1u;
			float          v0   = 0.0f;
			float          v1   = 0.0f;

			if (k0_e < K) {
				const uint32_t g0 = k0_e / group_size;
				if (g0 != prev_g) {
					prev_g = g0;
					sc_val = read_plane_scalar_f32(
						sc, scale_dtype,
						static_cast<uint64_t>(g0) * static_cast<uint64_t>(R_total) + ur64);
					uint32_t z = 8u;
					if (has_qz) {
						const uint32_t zw = qz[static_cast<uint64_t>(g0) * r_words + col];
						z                 = (zw >> shift) & 0xFu;
					}
					zf_val = static_cast<float>(z);
				}
				const uint32_t q0 = (qw[static_cast<uint64_t>(k0_e) * r_words + col] >> shift) & 0xFu;
				v0                = (static_cast<float>(q0) - zf_val) * sc_val;
			}
			if (k1_e < K) {
				const uint32_t g1 = k1_e / group_size;
				if (g1 != prev_g) {
					prev_g = g1;
					sc_val = read_plane_scalar_f32(
						sc, scale_dtype,
						static_cast<uint64_t>(g1) * static_cast<uint64_t>(R_total) + ur64);
					uint32_t z = 8u;
					if (has_qz) {
						const uint32_t zw = qz[static_cast<uint64_t>(g1) * r_words + col];
						z                 = (zw >> shift) & 0xFu;
					}
					zf_val = static_cast<float>(z);
				}
				const uint32_t q1 = (qw[static_cast<uint64_t>(k1_e) * r_words + col] >> shift) & 0xFu;
				v1                = (static_cast<float>(q1) - zf_val) * sc_val;
			}
			const uint32_t pk = wmma_pack2<gpu_f16>(v0, v1);
			gpu_memcpy(dst + 2u * j, &pk, sizeof(pk));
		}
		return;
	}

	if (kind == AWQ_GPTQ_KIND_AWQ_GEMV) {
		const uint32_t *qw_row = reinterpret_cast<const uint32_t *>(
			reinterpret_cast<const uint8_t *>(qw) + ur64 * static_cast<uint64_t>(w_row_bytes));
		const uint8_t  *sc_row = sc + ur64 * static_cast<uint64_t>(s_row_bytes);
		const uint32_t *qz_row =
			has_qz ? reinterpret_cast<const uint32_t *>(
					 reinterpret_cast<const uint8_t *>(qz) +
					 ur64 * static_cast<uint64_t>(z_row_bytes))
			       : nullptr;
		uint32_t prev_g = 0xFFFFFFFFu;
		float    sc_val = 0.0f;
		float    zf_val = 8.0f;

		for (uint32_t j = 0u; j < 8u; j++) {
			const uint32_t k0_e = kb + 2u * j;
			const uint32_t k1_e = k0_e + 1u;
			float          v0   = 0.0f;
			float          v1   = 0.0f;
			const uint32_t ww   = (k0_e < K) ? qw_row[k0_e >> 3] : 0u;

			if (k0_e < K) {
				const uint32_t g0 = k0_e / group_size;
				if (g0 != prev_g) {
					prev_g = g0;
					sc_val = read_plane_scalar_f32(
						sc_row, scale_dtype, static_cast<uint64_t>(g0));
					uint32_t z = 8u;
					if (has_qz) {
						const uint32_t zw = qz_row[g0 >> 3];
						z                 = (zw >> ((g0 & 7u) * 4u)) & 0xFu;
					}
					zf_val = static_cast<float>(z);
				}
				const uint32_t q0 = (ww >> ((k0_e & 7u) * 4u)) & 0xFu;
				v0                = (static_cast<float>(q0) - zf_val) * sc_val;
			}
			if (k1_e < K) {
				const uint32_t g1 = k1_e / group_size;
				if (g1 != prev_g) {
					prev_g = g1;
					sc_val = read_plane_scalar_f32(
						sc_row, scale_dtype, static_cast<uint64_t>(g1));
					uint32_t z = 8u;
					if (has_qz) {
						const uint32_t zw = qz_row[g1 >> 3];
						z                 = (zw >> ((g1 & 7u) * 4u)) & 0xFu;
					}
					zf_val = static_cast<float>(z);
				}
				const uint32_t q1 = (ww >> ((k1_e & 7u) * 4u)) & 0xFu;
				v1                = (static_cast<float>(q1) - zf_val) * sc_val;
			}
			const uint32_t pk = wmma_pack2<gpu_f16>(v0, v1);
			gpu_memcpy(dst + 2u * j, &pk, sizeof(pk));
		}
		return;
	}

	/* Gptq (4-bit or 8-bit) */
	const uint32_t ng     = K / group_size;
	const uint32_t pack   = (bits == 8u) ? 4u : 8u;
	const uint32_t mask   = (bits == 8u) ? 0xFFu : 0xFu;
	const uint32_t z_sym  = (bits == 8u) ? 128u : 8u;
	const uint64_t r_pack = has_qz ? static_cast<uint64_t>(R_total / pack) : 0ull;
	const uint64_t r_col  = ur64 / pack;
	const uint32_t r_sh   = (ur % pack) * bits;
	uint32_t       prev_g = 0xFFFFFFFFu;
	float          sc_val = 0.0f;
	float          zf_val = static_cast<float>(z_sym);

	for (uint32_t j = 0u; j < 8u; j++) {
		const uint32_t k0_e = kb + 2u * j;
		const uint32_t k1_e = k0_e + 1u;
		float          v0   = 0.0f;
		float          v1   = 0.0f;
		const uint32_t ww =
			(k0_e < K) ? qw[static_cast<uint64_t>(k0_e / pack) * static_cast<uint64_t>(R_total) + ur64]
				   : 0u;

		if (k0_e < K) {
			uint32_t g0      = 0u;
			bool     g0_ok   = true;
			if (has_gidx) {
				const int32_t gi = g_idx[k0_e];
				g0_ok            = (gi >= 0 && static_cast<uint32_t>(gi) < ng);
				g0               = static_cast<uint32_t>(gi);
			} else {
				g0 = k0_e / group_size;
			}
			if (g0_ok) {
				if (g0 != prev_g) {
					prev_g = g0;
					sc_val = read_plane_scalar_f32(
						sc, scale_dtype,
						static_cast<uint64_t>(g0) * static_cast<uint64_t>(R_total) + ur64);
					uint32_t z = z_sym;
					if (has_qz) {
						const uint32_t zw    = qz[static_cast<uint64_t>(g0) * r_pack + r_col];
						const uint32_t z_raw = (zw >> r_sh) & mask;
						z                    = z_plus_1 ? (z_raw + 1u) : z_raw;
					}
					zf_val = static_cast<float>(z);
				}
				const uint32_t q0 = (ww >> ((k0_e % pack) * bits)) & mask;
				v0                = (static_cast<float>(q0) - zf_val) * sc_val;
			}
		}
		if (k1_e < K) {
			uint32_t g1    = 0u;
			bool     g1_ok = true;
			if (has_gidx) {
				const int32_t gi = g_idx[k1_e];
				g1_ok            = (gi >= 0 && static_cast<uint32_t>(gi) < ng);
				g1               = static_cast<uint32_t>(gi);
			} else {
				g1 = k1_e / group_size;
			}
			if (g1_ok) {
				if (g1 != prev_g) {
					prev_g = g1;
					sc_val = read_plane_scalar_f32(
						sc, scale_dtype,
						static_cast<uint64_t>(g1) * static_cast<uint64_t>(R_total) + ur64);
					uint32_t z = z_sym;
					if (has_qz) {
						const uint32_t zw    = qz[static_cast<uint64_t>(g1) * r_pack + r_col];
						const uint32_t z_raw = (zw >> r_sh) & mask;
						z                    = z_plus_1 ? (z_raw + 1u) : z_raw;
					}
					zf_val = static_cast<float>(z);
				}
				const uint32_t q1 = (ww >> ((k1_e % pack) * bits)) & mask;
				v1                = (static_cast<float>(q1) - zf_val) * sc_val;
			}
		}
		const uint32_t pk = wmma_pack2<gpu_f16>(v0, v1);
		gpu_memcpy(dst + 2u * j, &pk, sizeof(pk));
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_awq_gptq_wmma(
	const float    *X,
	const uint32_t *qweight,
	const uint8_t  *scales,
	const uint32_t *qzeros,
	const int32_t  *g_idx,
	const float    *bias,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        bits,
	uint32_t        group_size,
	uint32_t        scale_dtype,
	uint32_t        flags,
	uint32_t        w_row_bytes,
	uint32_t        s_row_bytes,
	uint32_t        z_row_bytes,
	uint32_t        has_bias)
{
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;

	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;

	hip_wmma_gemm_block<gpu_f16>(
		X + static_cast<uint64_t>(m0) * static_cast<uint64_t>(K),
		rows_valid, K,
		Y + static_cast<uint64_t>(m0) * static_cast<uint64_t>(R), R,
		bias, has_bias, n0, R,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			awq_gptq_wmma_load_b_tile_f16(
				sh_B, qweight, scales, qzeros, g_idx, K, R, bits, group_size,
				scale_dtype, flags, w_row_bytes, s_row_bytes, z_row_bytes,
				0u, n0, R, k0, tid);
		});
}

/* -------------------------------------------------------------------------- */
/* 3. moe_gate_up_swiglu_awq_gptq: separate or fused AWQ/GPTQ MoE Gate+Up     */
/*    Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)     */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_gate_up_swiglu_awq_gptq(
	const float    *X,
	const uint32_t *g_qw,
	const uint8_t  *g_sc,
	const uint32_t *g_qz,
	const int32_t  *g_gidx,
	const uint32_t *u_qw,
	const uint8_t  *u_sc,
	const uint32_t *u_qz,
	const int32_t  *u_gidx,
	const int32_t  *expert_ids,
	float          *moe_act,
	uint32_t        n_tokens,
	uint32_t        d_model,
	uint32_t        d_ff_exp,
	uint32_t        top_k,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        fused_gate_up,
	uint32_t        g_bits,
	uint32_t        g_group_size,
	uint32_t        g_scale_dtype,
	uint32_t        g_flags,
	uint32_t        g_w_row_bytes,
	uint32_t        g_s_row_bytes,
	uint32_t        g_z_row_bytes,
	uint32_t        u_bits,
	uint32_t        u_group_size,
	uint32_t        u_scale_dtype,
	uint32_t        u_flags,
	uint32_t        u_w_row_bytes,
	uint32_t        u_s_row_bytes,
	uint32_t        u_z_row_bytes,
	uint64_t        g_w_exp_stride,
	uint64_t        g_s_exp_stride,
	uint64_t        g_z_exp_stride,
	uint64_t        g_gi_exp_stride,
	uint64_t        u_w_exp_stride,
	uint64_t        u_s_exp_stride,
	uint64_t        u_z_exp_stride,
	uint64_t        u_gi_exp_stride)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint64_t le      = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
	const uint32_t t       = tk / top_k;
	const uint32_t r_total = (fused_gate_up != 0u) ? (2u * d_ff_exp) : d_ff_exp;
	const uint32_t ur      = (fused_gate_up != 0u) ? (r + d_ff_exp) : r;
	const float   *xt      = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);

	const uint32_t *g_qw_e = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(g_qw) + le * g_w_exp_stride);
	const uint8_t  *g_sc_e = g_sc + le * g_s_exp_stride;
	const uint32_t *g_qz_e = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(g_qz) + le * g_z_exp_stride);
	const int32_t  *g_gi_e = reinterpret_cast<const int32_t *>(
		reinterpret_cast<const uint8_t *>(g_gidx) + le * g_gi_exp_stride);

	const uint32_t *u_qw_e = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(u_qw) + le * u_w_exp_stride);
	const uint8_t  *u_sc_e = u_sc + le * u_s_exp_stride;
	const uint32_t *u_qz_e = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(u_qz) + le * u_z_exp_stride);
	const int32_t  *u_gi_e = reinterpret_cast<const int32_t *>(
		reinterpret_cast<const uint8_t *>(u_gidx) + le * u_gi_exp_stride);

	const float g = dot_awq_gptq_wave32(xt, g_qw_e, g_sc_e, g_qz_e, g_gi_e, d_model, r_total, r,
					    g_bits, g_group_size, g_scale_dtype, g_flags,
					    g_w_row_bytes, g_s_row_bytes, g_z_row_bytes, lane);
	const float u = dot_awq_gptq_wave32(xt, u_qw_e, u_sc_e, u_qz_e, u_gi_e, d_model, r_total, ur,
					    u_bits, u_group_size, u_scale_dtype, u_flags,
					    u_w_row_bytes, u_s_row_bytes, u_z_row_bytes, lane);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) +
			static_cast<uint64_t>(r)] = silu_f32(g) * u;
}

/* -------------------------------------------------------------------------- */
/* 4. moe_down_weighted_reduce_awq_gptq: AWQ/GPTQ MoE Down + Weighted Reduce  */
/*    Grid: (ceil(d_model / 4), n_tokens, 1), Block: (128, 1, 1)              */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_down_weighted_reduce_awq_gptq(
	const float    *moe_act,
	const uint32_t *d_qw,
	const uint8_t  *d_sc,
	const uint32_t *d_qz,
	const int32_t  *d_gidx,
	const int32_t  *expert_ids,
	const float    *expert_weights,
	float          *out,
	uint32_t        n_tokens,
	uint32_t        d_model,
	uint32_t        d_ff_exp,
	uint32_t        top_k,
	uint32_t        exp_start,
	uint32_t        exp_end,
	uint32_t        bits,
	uint32_t        group_size,
	uint32_t        scale_dtype,
	uint32_t        flags,
	uint32_t        w_row_bytes,
	uint32_t        s_row_bytes,
	uint32_t        z_row_bytes,
	uint64_t        w_exp_stride,
	uint64_t        s_exp_stride,
	uint64_t        z_exp_stride,
	uint64_t        gi_exp_stride)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t       = blockIdx.y;
	if (r >= d_model || t >= n_tokens)
		return;

	const uint64_t r64 = static_cast<uint64_t>(r);
	float          acc = 0.0f;
	for (uint32_t s = 0u; s < top_k; s++) {
		const uint64_t tk  = static_cast<uint64_t>(t) * static_cast<uint64_t>(top_k) +
				     static_cast<uint64_t>(s);
		const int32_t  eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue;
		const uint64_t  le     = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
		const float    *act    = moe_act + tk * static_cast<uint64_t>(d_ff_exp);
		const uint32_t *qw_e   = reinterpret_cast<const uint32_t *>(
			reinterpret_cast<const uint8_t *>(d_qw) + le * w_exp_stride);
		const uint8_t  *sc_e   = d_sc + le * s_exp_stride;
		const uint32_t *qz_e   = reinterpret_cast<const uint32_t *>(
			reinterpret_cast<const uint8_t *>(d_qz) + le * z_exp_stride);
		const int32_t  *gi_e   = reinterpret_cast<const int32_t *>(
			reinterpret_cast<const uint8_t *>(d_gidx) + le * gi_exp_stride);
		const float     dv     = dot_awq_gptq_wave32(act, qw_e, sc_e, qz_e, gi_e, d_ff_exp,
							     d_model, r, bits, group_size,
							     scale_dtype, flags, w_row_bytes,
							     s_row_bytes, z_row_bytes, lane);
		acc = fmaf(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + r64] = acc;
}

/* -------------------------------------------------------------------------- */
/* 5. moe_grouped_gate_up_swiglu_awq_gptq_wmma: token-grouped MoE Gate+Up     */
/*    Grid: (ceil(d_ff_exp / 64), max_tiles, 1), Block: (128, 1, 1)           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_grouped_gate_up_swiglu_awq_gptq_wmma(
	const float      *sorted_x,
	const uint32_t   *g_qw,
	const uint8_t    *g_sc,
	const uint32_t   *g_qz,
	const int32_t    *g_gidx,
	const uint32_t   *u_qw,
	const uint8_t    *u_sc,
	const uint32_t   *u_qz,
	const int32_t    *u_gidx,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *sorted_act,
	uint32_t          d_model,
	uint32_t          d_ff_exp,
	uint32_t          fused_gate_up,
	uint32_t          g_bits,
	uint32_t          g_group_size,
	uint32_t          g_scale_dtype,
	uint32_t          g_flags,
	uint32_t          g_w_row_bytes,
	uint32_t          g_s_row_bytes,
	uint32_t          g_z_row_bytes,
	uint32_t          u_bits,
	uint32_t          u_group_size,
	uint32_t          u_scale_dtype,
	uint32_t          u_flags,
	uint32_t          u_w_row_bytes,
	uint32_t          u_s_row_bytes,
	uint32_t          u_z_row_bytes,
	uint64_t          g_w_exp_stride,
	uint64_t          g_s_exp_stride,
	uint64_t          g_z_exp_stride,
	uint64_t          g_gi_exp_stride,
	uint64_t          u_w_exp_stride,
	uint64_t          u_s_exp_stride,
	uint64_t          u_z_exp_stride,
	uint64_t          u_gi_exp_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_ff_exp)
		return;

	const uint64_t le        = static_cast<uint64_t>(tile.local_exp);
	const uint32_t r_total   = (fused_gate_up != 0u) ? (2u * d_ff_exp) : d_ff_exp;
	const uint32_t u_row_off = (fused_gate_up != 0u) ? d_ff_exp : 0u;

	const uint32_t *g_qw_e = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(g_qw) + le * g_w_exp_stride);
	const uint8_t  *g_sc_e = g_sc + le * g_s_exp_stride;
	const uint32_t *g_qz_e = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(g_qz) + le * g_z_exp_stride);
	const int32_t  *g_gi_e = reinterpret_cast<const int32_t *>(
		reinterpret_cast<const uint8_t *>(g_gidx) + le * g_gi_exp_stride);

	const uint32_t *u_qw_e = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(u_qw) + le * u_w_exp_stride);
	const uint8_t  *u_sc_e = u_sc + le * u_s_exp_stride;
	const uint32_t *u_qz_e = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(u_qz) + le * u_z_exp_stride);
	const int32_t  *u_gi_e = reinterpret_cast<const int32_t *>(
		reinterpret_cast<const uint8_t *>(u_gidx) + le * u_gi_exp_stride);

	hip_wmma_gemm2_swiglu_block<gpu_f16>(
		sorted_x + static_cast<uint64_t>(tile.m_start) * static_cast<uint64_t>(d_model),
		tile.m_len, d_model,
		sorted_act + static_cast<uint64_t>(tile.m_start) * static_cast<uint64_t>(d_ff_exp),
		d_ff_exp, n0, d_ff_exp,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			awq_gptq_wmma_load_b_tile_f16(
				sh_B, g_qw_e, g_sc_e, g_qz_e, g_gi_e, d_model, r_total,
				g_bits, g_group_size, g_scale_dtype, g_flags,
				g_w_row_bytes, g_s_row_bytes, g_z_row_bytes,
				0u, n0, d_ff_exp, k0, tid);
		},
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			awq_gptq_wmma_load_b_tile_f16(
				sh_B, u_qw_e, u_sc_e, u_qz_e, u_gi_e, d_model, r_total,
				u_bits, u_group_size, u_scale_dtype, u_flags,
				u_w_row_bytes, u_s_row_bytes, u_z_row_bytes,
				u_row_off, n0, d_ff_exp, k0, tid);
		});
}

/* -------------------------------------------------------------------------- */
/* 6. moe_grouped_down_awq_gptq_wmma: token-grouped MoE Down WMMA             */
/*    Grid: (ceil(d_model / 64), max_tiles, 1), Block: (128, 1, 1)            */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_grouped_down_awq_gptq_wmma(
	const float      *sorted_act,
	const uint32_t   *d_qw,
	const uint8_t    *d_sc,
	const uint32_t   *d_qz,
	const int32_t    *d_gidx,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *sorted_out,
	uint32_t          d_ff_exp,
	uint32_t          d_model,
	uint32_t          bits,
	uint32_t          group_size,
	uint32_t          scale_dtype,
	uint32_t          flags,
	uint32_t          w_row_bytes,
	uint32_t          s_row_bytes,
	uint32_t          z_row_bytes,
	uint64_t          w_exp_stride,
	uint64_t          s_exp_stride,
	uint64_t          z_exp_stride,
	uint64_t          gi_exp_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_model)
		return;

	const uint64_t  le   = static_cast<uint64_t>(tile.local_exp);
	const uint32_t *qw_e = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(d_qw) + le * w_exp_stride);
	const uint8_t  *sc_e = d_sc + le * s_exp_stride;
	const uint32_t *qz_e = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(d_qz) + le * z_exp_stride);
	const int32_t  *gi_e = reinterpret_cast<const int32_t *>(
		reinterpret_cast<const uint8_t *>(d_gidx) + le * gi_exp_stride);

	hip_wmma_gemm_block<gpu_f16>(
		sorted_act + static_cast<uint64_t>(tile.m_start) * static_cast<uint64_t>(d_ff_exp),
		tile.m_len, d_ff_exp,
		sorted_out + static_cast<uint64_t>(tile.m_start) * static_cast<uint64_t>(d_model),
		d_model, nullptr, 0u, n0, d_model,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			awq_gptq_wmma_load_b_tile_f16(
				sh_B, qw_e, sc_e, qz_e, gi_e, d_ff_exp, d_model, bits, group_size,
				scale_dtype, flags, w_row_bytes, s_row_bytes, z_row_bytes,
				0u, n0, d_model, k0, tid);
		});
}

#endif /* CINDER_QUANT_AWQ_GPTQ_HIP */
