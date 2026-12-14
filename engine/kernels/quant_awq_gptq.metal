/*
 * Cinder: engine/kernels/quant_awq_gptq.metal
 *
 * Native zero-copy AutoAWQ (gemm / gemv) and AutoGPTQ / GPTQModel (4-bit & 8-bit,
 * symmetric & asymmetric, gptq & gptq_v2, desc_act false & true) Metal 3.1 MSL kernels
 * (WeightFormat::AwqGptq):
 *   - Plane 0: qweight (I32)
 *       * AwqGemm: [K, R/8]       (4-bit, AWQ order_map interleaved along R)
 *       * AwqGemv: [R, K/8]       (4-bit, sequential nibbles along K)
 *       * Gptq:    [K/pack, R]    (4|8-bit, sequential along K; pack = 32/bits)
 *   - Plane 1: scales (F16 | BF16 | F32)
 *       * AwqGemm / Gptq: [ng, R]
 *       * AwqGemv:        [R, ng]
 *   - Plane 2 (optional, has_qzeros): qzeros (I32)
 *       * AwqGemm: [ng, R/8]
 *       * AwqGemv: [R, ng/8]
 *       * Gptq:    [ng, R/pack]   (+1 when zero_plus_one)
 *   - Plane 2 or 3 (optional, has_g_idx, Gptq only): g_idx (I32) [K]
 *
 * When CINDER_METAL4_COMPANION is defined by metal4_ops.metal, only the format
 * constants and awq_gptq_load_b_tile tile loader are exposed for
 * metal4_quant_awq_gptq.metal.
 */
#ifndef CINDER_ENGINE_QUANT_AWQ_GPTQ_METAL
#define CINDER_ENGINE_QUANT_AWQ_GPTQ_METAL

constant uint AWQ_GPTQ_KIND_AWQ_GEMM = 0u;
constant uint AWQ_GPTQ_KIND_AWQ_GEMV = 1u;
constant uint AWQ_GPTQ_KIND_GPTQ     = 2u;

constant uint kAwqGemmReverseShift[8] = {0u, 16u, 4u, 20u, 8u, 24u, 12u, 28u};

/* -------------------------------------------------------------------------- */
/* Cooperative [64 x 32] AWQ/GPTQ weight tile loader (matrix-core B operand)  */
/*                                                                            */
/* 128 threads fill sh_B[64][LD]: thread tid owns row n = tid >> 1 and the    */
/* 16 k-elements [k0 + 16 * (tid & 1), +16). Elements with n >= n_valid or    */
/* k >= K are zero padded. Shared by Metal 3.1 (_mma, LD = 36) and Metal 4    */
/* (_mpp, LD = 32).                                                           */
/* -------------------------------------------------------------------------- */

template <typename T_TILE, uint LD>
inline void awq_gptq_load_b_tile(threadgroup T_TILE *sh_B,
				 device const uint  *qweight,
				 device const uchar *scales,
				 device const uint  *qzeros,
				 device const int   *g_idx,
				 uint                row_first,
				 uint                n_valid,
				 uint                k0,
				 uint                K,
				 uint                mat_R,
				 uint                kind,
				 uint                bits,
				 uint                group_size,
				 uint                n_groups,
				 uint                scale_dtype,
				 uint                has_qzeros,
				 uint                zero_plus_one,
				 uint                has_g_idx,
				 uint                tid)
{
	const uint n  = tid >> 1;
	const uint h  = tid & 1u;
	const uint kb = k0 + h * 16u;
	threadgroup T_TILE *dst = sh_B + n * LD + h * 16u;

	if (n >= n_valid || kb >= K) {
		#pragma unroll
		for (uint t = 0u; t < 16u; t++)
			dst[t] = T_TILE(0.0f);
		return;
	}

	const uint row = row_first + n;
	uint  cur_g  = 0xFFFFFFFFu;
	float cur_sc = 0.0f;
	float cur_zf = 0.0f;

	if (kind == AWQ_GPTQ_KIND_AWQ_GEMM) {
		const uint r_words = mat_R >> 3;
		const uint col     = row >> 3;
		const uint shift   = kAwqGemmReverseShift[row & 7u];
		#pragma unroll
		for (uint t = 0u; t < 16u; t++) {
			const uint k = kb + t;
			float val = 0.0f;
			if (k < K) {
				const uint g = k / group_size;
				if (g != cur_g) {
					cur_g  = g;
					cur_sc = read_plane_scalar_f32(scales, scale_dtype,
								       ulong(g) * ulong(mat_R) + ulong(row));
					const uint z = (has_qzeros != 0u)
							       ? ((qzeros[ulong(g) * ulong(r_words) + ulong(col)] >> shift) & 0xFu)
							       : 8u;
					cur_zf = float(z);
				}
				const uint ww = qweight[ulong(k) * ulong(r_words) + ulong(col)];
				const uint q  = (ww >> shift) & 0xFu;
				val = (float(q) - cur_zf) * cur_sc;
			}
			dst[t] = T_TILE(val);
		}
		return;
	}

	if (kind == AWQ_GPTQ_KIND_AWQ_GEMV) {
		device const uint *qw_row = qweight + ulong(row) * ulong(K >> 3);
		const ulong sc_base       = ulong(row) * ulong(n_groups);
		device const uint *qz_row = qzeros + ulong(row) * ulong(n_groups >> 3);
		#pragma unroll
		for (uint u = 0u; u < 2u; u++) {
			const uint k_base = kb + u * 8u;
			if (k_base < K) {
				const uint ww = qw_row[k_base >> 3];
				#pragma unroll
				for (uint j = 0u; j < 8u; j++) {
					const uint k = k_base + j;
					const uint g = k / group_size;
					if (g != cur_g) {
						cur_g  = g;
						cur_sc = read_plane_scalar_f32(scales, scale_dtype,
									       sc_base + ulong(g));
						const uint z = (has_qzeros != 0u)
								       ? ((qz_row[g >> 3] >> ((g & 7u) * 4u)) & 0xFu)
								       : 8u;
						cur_zf = float(z);
					}
					const uint q = (ww >> (j * 4u)) & 0xFu;
					dst[u * 8u + j] = T_TILE((float(q) - cur_zf) * cur_sc);
				}
			} else {
				#pragma unroll
				for (uint j = 0u; j < 8u; j++)
					dst[u * 8u + j] = T_TILE(0.0f);
			}
		}
		return;
	}

	/* AWQ_GPTQ_KIND_GPTQ (4-bit or 8-bit) */
	const uint pack   = (bits == 8u) ? 4u : 8u;
	const uint mask   = (bits == 8u) ? 0xFFu : 0xFu;
	const uint z_sym  = 1u << (bits - 1u);
	const uint r_pack = mat_R / pack;
	const uint r_col  = row / pack;
	const uint r_sh   = (row % pack) * bits;

	if (bits == 4u) {
		#pragma unroll
		for (uint u = 0u; u < 2u; u++) {
			const uint k_base = kb + u * 8u;
			if (k_base < K) {
				const uint ww = qweight[ulong(k_base >> 3) * ulong(mat_R) + ulong(row)];
				#pragma unroll
				for (uint j = 0u; j < 8u; j++) {
					const uint k = k_base + j;
					const uint g = (has_g_idx != 0u) ? uint(g_idx[k]) : (k / group_size);
					if (g != cur_g) {
						cur_g  = g;
						cur_sc = read_plane_scalar_f32(scales, scale_dtype,
									       ulong(g) * ulong(mat_R) + ulong(row));
						uint z = z_sym;
						if (has_qzeros != 0u) {
							const uint zw    = qzeros[ulong(g) * ulong(r_pack) + ulong(r_col)];
							const uint z_raw = (zw >> r_sh) & 0xFu;
							z = (zero_plus_one != 0u) ? (z_raw + 1u) : z_raw;
						}
						cur_zf = float(z);
					}
					const uint q = (ww >> (j * 4u)) & 0xFu;
					dst[u * 8u + j] = T_TILE((float(q) - cur_zf) * cur_sc);
				}
			} else {
				#pragma unroll
				for (uint j = 0u; j < 8u; j++)
					dst[u * 8u + j] = T_TILE(0.0f);
			}
		}
	} else {
		#pragma unroll
		for (uint u = 0u; u < 4u; u++) {
			const uint k_base = kb + u * 4u;
			if (k_base < K) {
				const uint ww = qweight[ulong(k_base >> 2) * ulong(mat_R) + ulong(row)];
				#pragma unroll
				for (uint j = 0u; j < 4u; j++) {
					const uint k = k_base + j;
					const uint g = (has_g_idx != 0u) ? uint(g_idx[k]) : (k / group_size);
					if (g != cur_g) {
						cur_g  = g;
						cur_sc = read_plane_scalar_f32(scales, scale_dtype,
									       ulong(g) * ulong(mat_R) + ulong(row));
						uint z = z_sym;
						if (has_qzeros != 0u) {
							const uint zw    = qzeros[ulong(g) * ulong(r_pack) + ulong(r_col)];
							const uint z_raw = (zw >> r_sh) & mask;
							z = (zero_plus_one != 0u) ? (z_raw + 1u) : z_raw;
						}
						cur_zf = float(z);
					}
					const uint q = (ww >> (j * 8u)) & 0xFFu;
					dst[u * 4u + j] = T_TILE((float(q) - cur_zf) * cur_sc);
				}
			} else {
				#pragma unroll
				for (uint j = 0u; j < 4u; j++)
					dst[u * 4u + j] = T_TILE(0.0f);
			}
		}
	}
}

#ifndef CINDER_METAL4_COMPANION

/* -------------------------------------------------------------------------- */
/* Vectorized simdgroup dot-product primitives (32 lanes -> scalar sum)       */
/* -------------------------------------------------------------------------- */

inline float dot_awq_gptq_simd(device const float *x,
			       device const uint  *qweight,
			       device const uchar *scales,
			       device const uint  *qzeros,
			       device const int   *g_idx,
			       uint                row,
			       uint                K,
			       uint                mat_R,
			       uint                kind,
			       uint                bits,
			       uint                group_size,
			       uint                n_groups,
			       uint                scale_dtype,
			       uint                has_qzeros,
			       uint                zero_plus_one,
			       uint                has_g_idx,
			       uint                lane)
{
	float sum    = 0.0f;
	uint  cur_g  = 0xFFFFFFFFu;
	float cur_sc = 0.0f;
	float cur_zf = 0.0f;

	if (kind == AWQ_GPTQ_KIND_AWQ_GEMM) {
		const uint r_words = mat_R >> 3;
		const uint col     = row >> 3;
		const uint shift   = kAwqGemmReverseShift[row & 7u];
		for (uint k = lane; k < K; k += 32u) {
			const uint g = k / group_size;
			if (g != cur_g) {
				cur_g  = g;
				cur_sc = read_plane_scalar_f32(scales, scale_dtype,
							       ulong(g) * ulong(mat_R) + ulong(row));
				const uint z = (has_qzeros != 0u)
						       ? ((qzeros[ulong(g) * ulong(r_words) + ulong(col)] >> shift) & 0xFu)
						       : 8u;
				cur_zf = float(z);
			}
			const uint  ww = qweight[ulong(k) * ulong(r_words) + ulong(col)];
			const uint  q  = (ww >> shift) & 0xFu;
			const float w  = (float(q) - cur_zf) * cur_sc;
			sum = fma(w, x[k], sum);
		}
		return simd_sum(sum);
	}

	if (kind == AWQ_GPTQ_KIND_AWQ_GEMV) {
		const uint n_words        = K >> 3;
		device const uint *qw_row = qweight + ulong(row) * ulong(n_words);
		const ulong sc_base       = ulong(row) * ulong(n_groups);
		device const uint *qz_row = qzeros + ulong(row) * ulong(n_groups >> 3);
		const bool aligned_gs     = ((group_size & 7u) == 0u);
		for (uint wi = lane; wi < n_words; wi += 32u) {
			const uint ww     = qw_row[wi];
			const uint k_base = wi << 3;
			if (aligned_gs) {
				const uint g = k_base / group_size;
				if (g != cur_g) {
					cur_g  = g;
					cur_sc = read_plane_scalar_f32(scales, scale_dtype,
								       sc_base + ulong(g));
					const uint z = (has_qzeros != 0u)
							       ? ((qz_row[g >> 3] >> ((g & 7u) * 4u)) & 0xFu)
							       : 8u;
					cur_zf = float(z);
				}
				#pragma unroll
				for (uint j = 0u; j < 8u; j++) {
					const uint  q = (ww >> (j * 4u)) & 0xFu;
					const float w = (float(q) - cur_zf) * cur_sc;
					sum = fma(w, x[k_base + j], sum);
				}
			} else {
				#pragma unroll
				for (uint j = 0u; j < 8u; j++) {
					const uint k = k_base + j;
					const uint g = k / group_size;
					if (g != cur_g) {
						cur_g  = g;
						cur_sc = read_plane_scalar_f32(scales, scale_dtype,
									       sc_base + ulong(g));
						const uint z = (has_qzeros != 0u)
								       ? ((qz_row[g >> 3] >> ((g & 7u) * 4u)) & 0xFu)
								       : 8u;
						cur_zf = float(z);
					}
					const uint  q = (ww >> (j * 4u)) & 0xFu;
					const float w = (float(q) - cur_zf) * cur_sc;
					sum = fma(w, x[k], sum);
				}
			}
		}
		return simd_sum(sum);
	}

	/* AWQ_GPTQ_KIND_GPTQ (4-bit or 8-bit) */
	const uint pack   = (bits == 8u) ? 4u : 8u;
	const uint mask   = (bits == 8u) ? 0xFFu : 0xFu;
	const uint z_sym  = 1u << (bits - 1u);
	const uint n_kp   = K / pack;
	const uint r_pack = mat_R / pack;
	const uint r_col  = row / pack;
	const uint r_sh   = (row % pack) * bits;
	const bool fast_g = (has_g_idx == 0u) && ((group_size & (pack - 1u)) == 0u);

	for (uint kp = lane; kp < n_kp; kp += 32u) {
		const uint ww     = qweight[ulong(kp) * ulong(mat_R) + ulong(row)];
		const uint k_base = kp * pack;
		if (fast_g) {
			const uint g = k_base / group_size;
			if (g != cur_g) {
				cur_g  = g;
				cur_sc = read_plane_scalar_f32(scales, scale_dtype,
							       ulong(g) * ulong(mat_R) + ulong(row));
				uint z = z_sym;
				if (has_qzeros != 0u) {
					const uint zw    = qzeros[ulong(g) * ulong(r_pack) + ulong(r_col)];
					const uint z_raw = (zw >> r_sh) & mask;
					z = (zero_plus_one != 0u) ? (z_raw + 1u) : z_raw;
				}
				cur_zf = float(z);
			}
			for (uint j = 0u; j < pack; j++) {
				const uint  q = (ww >> (j * bits)) & mask;
				const float w = (float(q) - cur_zf) * cur_sc;
				sum = fma(w, x[k_base + j], sum);
			}
		} else {
			for (uint j = 0u; j < pack; j++) {
				const uint k = k_base + j;
				const uint g = (has_g_idx != 0u) ? uint(g_idx[k]) : (k / group_size);
				if (g != cur_g) {
					cur_g  = g;
					cur_sc = read_plane_scalar_f32(scales, scale_dtype,
								       ulong(g) * ulong(mat_R) + ulong(row));
					uint z = z_sym;
					if (has_qzeros != 0u) {
						const uint zw    = qzeros[ulong(g) * ulong(r_pack) + ulong(r_col)];
						const uint z_raw = (zw >> r_sh) & mask;
						z = (zero_plus_one != 0u) ? (z_raw + 1u) : z_raw;
					}
					cur_zf = float(z);
				}
				const uint  q = (ww >> (j * bits)) & mask;
				const float w = (float(q) - cur_zf) * cur_sc;
				sum = fma(w, x[k], sum);
			}
		}
	}
	return simd_sum(sum);
}

inline void dot_awq_gptq_4tok(device const float *x0,
			      device const float *x1,
			      device const float *x2,
			      device const float *x3,
			      device const uint  *qweight,
			      device const uchar *scales,
			      device const uint  *qzeros,
			      device const int   *g_idx,
			      uint                row,
			      uint                K,
			      uint                mat_R,
			      uint                kind,
			      uint                bits,
			      uint                group_size,
			      uint                n_groups,
			      uint                scale_dtype,
			      uint                has_qzeros,
			      uint                zero_plus_one,
			      uint                has_g_idx,
			      uint                lane,
			      thread float       &s0,
			      thread float       &s1,
			      thread float       &s2,
			      thread float       &s3)
{
	s0 = 0.0f;
	s1 = 0.0f;
	s2 = 0.0f;
	s3 = 0.0f;
	uint  cur_g  = 0xFFFFFFFFu;
	float cur_sc = 0.0f;
	float cur_zf = 0.0f;

	if (kind == AWQ_GPTQ_KIND_AWQ_GEMM) {
		const uint r_words = mat_R >> 3;
		const uint col     = row >> 3;
		const uint shift   = kAwqGemmReverseShift[row & 7u];
		for (uint k = lane; k < K; k += 32u) {
			const uint g = k / group_size;
			if (g != cur_g) {
				cur_g  = g;
				cur_sc = read_plane_scalar_f32(scales, scale_dtype,
							       ulong(g) * ulong(mat_R) + ulong(row));
				const uint z = (has_qzeros != 0u)
						       ? ((qzeros[ulong(g) * ulong(r_words) + ulong(col)] >> shift) & 0xFu)
						       : 8u;
				cur_zf = float(z);
			}
			const uint  ww = qweight[ulong(k) * ulong(r_words) + ulong(col)];
			const uint  q  = (ww >> shift) & 0xFu;
			const float w  = (float(q) - cur_zf) * cur_sc;
			s0 = fma(w, x0[k], s0);
			s1 = fma(w, x1[k], s1);
			s2 = fma(w, x2[k], s2);
			s3 = fma(w, x3[k], s3);
		}
	} else if (kind == AWQ_GPTQ_KIND_AWQ_GEMV) {
		const uint n_words        = K >> 3;
		device const uint *qw_row = qweight + ulong(row) * ulong(n_words);
		const ulong sc_base       = ulong(row) * ulong(n_groups);
		device const uint *qz_row = qzeros + ulong(row) * ulong(n_groups >> 3);
		const bool aligned_gs     = ((group_size & 7u) == 0u);
		for (uint wi = lane; wi < n_words; wi += 32u) {
			const uint ww     = qw_row[wi];
			const uint k_base = wi << 3;
			if (aligned_gs) {
				const uint g = k_base / group_size;
				if (g != cur_g) {
					cur_g  = g;
					cur_sc = read_plane_scalar_f32(scales, scale_dtype,
								       sc_base + ulong(g));
					const uint z = (has_qzeros != 0u)
							       ? ((qz_row[g >> 3] >> ((g & 7u) * 4u)) & 0xFu)
							       : 8u;
					cur_zf = float(z);
				}
				#pragma unroll
				for (uint j = 0u; j < 8u; j++) {
					const uint  q = (ww >> (j * 4u)) & 0xFu;
					const float w = (float(q) - cur_zf) * cur_sc;
					const uint  k = k_base + j;
					s0 = fma(w, x0[k], s0);
					s1 = fma(w, x1[k], s1);
					s2 = fma(w, x2[k], s2);
					s3 = fma(w, x3[k], s3);
				}
			} else {
				#pragma unroll
				for (uint j = 0u; j < 8u; j++) {
					const uint k = k_base + j;
					const uint g = k / group_size;
					if (g != cur_g) {
						cur_g  = g;
						cur_sc = read_plane_scalar_f32(scales, scale_dtype,
									       sc_base + ulong(g));
						const uint z = (has_qzeros != 0u)
								       ? ((qz_row[g >> 3] >> ((g & 7u) * 4u)) & 0xFu)
								       : 8u;
						cur_zf = float(z);
					}
					const uint  q = (ww >> (j * 4u)) & 0xFu;
					const float w = (float(q) - cur_zf) * cur_sc;
					s0 = fma(w, x0[k], s0);
					s1 = fma(w, x1[k], s1);
					s2 = fma(w, x2[k], s2);
					s3 = fma(w, x3[k], s3);
				}
			}
		}
	} else {
		/* AWQ_GPTQ_KIND_GPTQ (4-bit or 8-bit) */
		const uint pack   = (bits == 8u) ? 4u : 8u;
		const uint mask   = (bits == 8u) ? 0xFFu : 0xFu;
		const uint z_sym  = 1u << (bits - 1u);
		const uint n_kp   = K / pack;
		const uint r_pack = mat_R / pack;
		const uint r_col  = row / pack;
		const uint r_sh   = (row % pack) * bits;
		const bool fast_g = (has_g_idx == 0u) && ((group_size & (pack - 1u)) == 0u);

		for (uint kp = lane; kp < n_kp; kp += 32u) {
			const uint ww     = qweight[ulong(kp) * ulong(mat_R) + ulong(row)];
			const uint k_base = kp * pack;
			if (fast_g) {
				const uint g = k_base / group_size;
				if (g != cur_g) {
					cur_g  = g;
					cur_sc = read_plane_scalar_f32(scales, scale_dtype,
								       ulong(g) * ulong(mat_R) + ulong(row));
					uint z = z_sym;
					if (has_qzeros != 0u) {
						const uint zw    = qzeros[ulong(g) * ulong(r_pack) + ulong(r_col)];
						const uint z_raw = (zw >> r_sh) & mask;
						z = (zero_plus_one != 0u) ? (z_raw + 1u) : z_raw;
					}
					cur_zf = float(z);
				}
				for (uint j = 0u; j < pack; j++) {
					const uint  q = (ww >> (j * bits)) & mask;
					const float w = (float(q) - cur_zf) * cur_sc;
					const uint  k = k_base + j;
					s0 = fma(w, x0[k], s0);
					s1 = fma(w, x1[k], s1);
					s2 = fma(w, x2[k], s2);
					s3 = fma(w, x3[k], s3);
				}
			} else {
				for (uint j = 0u; j < pack; j++) {
					const uint k = k_base + j;
					const uint g = (has_g_idx != 0u) ? uint(g_idx[k]) : (k / group_size);
					if (g != cur_g) {
						cur_g  = g;
						cur_sc = read_plane_scalar_f32(scales, scale_dtype,
									       ulong(g) * ulong(mat_R) + ulong(row));
						uint z = z_sym;
						if (has_qzeros != 0u) {
							const uint zw    = qzeros[ulong(g) * ulong(r_pack) + ulong(r_col)];
							const uint z_raw = (zw >> r_sh) & mask;
							z = (zero_plus_one != 0u) ? (z_raw + 1u) : z_raw;
						}
						cur_zf = float(z);
					}
					const uint  q = (ww >> (j * bits)) & mask;
					const float w = (float(q) - cur_zf) * cur_sc;
					s0 = fma(w, x0[k], s0);
					s1 = fma(w, x1[k], s1);
					s2 = fma(w, x2[k], s2);
					s3 = fma(w, x3[k], s3);
				}
			}
		}
	}

	s0 = simd_sum(s0);
	s1 = simd_sum(s1);
	s2 = simd_sum(s2);
	s3 = simd_sum(s3);
}

/* -------------------------------------------------------------------------- */
/* 1. matmul_awq_gptq_gemv: decode (n_tokens == 1), 1 simdgroup per row       */
/*    Grid: (ceil(R / 4), 1, 1) TGs, 128 threads (4 simdgroups)               */
/* -------------------------------------------------------------------------- */

kernel void matmul_awq_gptq_gemv(device const float               *X       [[buffer(0)]],
				 device const uint                *qweight [[buffer(1)]],
				 device const uchar               *scales  [[buffer(2)]],
				 device const uint                *qzeros  [[buffer(3)]],
				 device const int                 *g_idx   [[buffer(4)]],
				 device const float               *bias    [[buffer(5)]],
				 device float                     *Y       [[buffer(6)]],
				 constant MetalAwqGptqMatmulParams &p      [[buffer(7)]],
				 uint tgid                                 [[threadgroup_position_in_grid]],
				 uint sg                                   [[simdgroup_index_in_threadgroup]],
				 uint lane                                 [[thread_index_in_simdgroup]],
				 uint n_sg                                 [[simdgroups_per_threadgroup]])
{
	const uint r = tgid * n_sg + sg;
	if (r >= p.R)
		return;

	const float s = dot_awq_gptq_simd(X, qweight, scales, qzeros, g_idx,
					  r, p.K, p.R, p.kind, p.bits,
					  p.group_size, p.n_groups, p.scale_dtype,
					  p.has_qzeros, p.zero_plus_one, p.has_g_idx, lane);
	if (lane == 0u) {
		const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
		Y[r] = s + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. matmul_awq_gptq_gemm: scalar prefill (n_tokens > 1), 4-token tiled      */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1) TGs, 128 threads             */
/* -------------------------------------------------------------------------- */

kernel void matmul_awq_gptq_gemm(device const float               *X       [[buffer(0)]],
				 device const uint                *qweight [[buffer(1)]],
				 device const uchar               *scales  [[buffer(2)]],
				 device const uint                *qzeros  [[buffer(3)]],
				 device const int                 *g_idx   [[buffer(4)]],
				 device const float               *bias    [[buffer(5)]],
				 device float                     *Y       [[buffer(6)]],
				 constant MetalAwqGptqMatmulParams &p      [[buffer(7)]],
				 uint2 tgid                                [[threadgroup_position_in_grid]],
				 uint  sg                                  [[simdgroup_index_in_threadgroup]],
				 uint  lane                                [[thread_index_in_simdgroup]],
				 uint  n_sg                                [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;

	const uint  nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;

	if (nt == 1u) {
		device const float *xt = X + ulong(t0) * ulong(p.K);
		const float s = dot_awq_gptq_simd(xt, qweight, scales, qzeros, g_idx,
						  r, p.K, p.R, p.kind, p.bits,
						  p.group_size, p.n_groups, p.scale_dtype,
						  p.has_qzeros, p.zero_plus_one, p.has_g_idx, lane);
		if (lane == 0u)
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = s + bv;
		return;
	}

	const ulong K64 = ulong(p.K);
	device const float *x0 = X + ulong(t0 + 0u) * K64;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K64;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K64;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K64;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	dot_awq_gptq_4tok(x0, x1, x2, x3, qweight, scales, qzeros, g_idx,
			  r, p.K, p.R, p.kind, p.bits,
			  p.group_size, p.n_groups, p.scale_dtype,
			  p.has_qzeros, p.zero_plus_one, p.has_g_idx, lane,
			  s0, s1, s2, s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 3. moe_gate_up_swiglu_awq_gptq: separate or fused MoE gate+up+SwiGLU       */
/*    Grid: (ceil(R / 4), n_tokens * top_k, 1) TGs, 128 threads               */
/* -------------------------------------------------------------------------- */

kernel void moe_gate_up_swiglu_awq_gptq(device const float           *X          [[buffer(0)]],
					device const uint            *gate_qw    [[buffer(1)]],
					device const uchar           *gate_s     [[buffer(2)]],
					device const uint            *gate_qz    [[buffer(3)]],
					device const int             *gate_gi    [[buffer(4)]],
					device const uint            *up_qw      [[buffer(5)]],
					device const uchar           *up_s       [[buffer(6)]],
					device const uint            *up_qz      [[buffer(7)]],
					device const int             *up_gi      [[buffer(8)]],
					device const int             *expert_ids [[buffer(9)]],
					device float                 *moe_act    [[buffer(10)]],
					constant MetalAwqGptqMoeParams &p        [[buffer(11)]],
					uint2 tgid                               [[threadgroup_position_in_grid]],
					uint  sg                                 [[simdgroup_index_in_threadgroup]],
					uint  lane                               [[thread_index_in_simdgroup]],
					uint  n_sg                               [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.R || tk >= p.n_tokens * p.top_k)
		return;

	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	const uint ur = (p.fused_gate_up != 0u) ? (p.R + r) : r;

	device const float *xt    = X + ulong(t) * ulong(p.K);
	device const uint  *g_qw  = (device const uint *)((device const uchar *)gate_qw + ulong(le) * p.g_w_stride);
	device const uchar *g_sc  = gate_s + ulong(le) * p.g_s_stride;
	device const uint  *g_qz  = (device const uint *)((device const uchar *)gate_qz + ulong(le) * p.g_qz_stride);
	device const int   *g_gi  = (device const int *)((device const uchar *)gate_gi + ulong(le) * p.g_gi_stride);

	device const uint  *u_qw  = (device const uint *)((device const uchar *)up_qw + ulong(le) * p.u_w_stride);
	device const uchar *u_sc  = up_s + ulong(le) * p.u_s_stride;
	device const uint  *u_qz  = (device const uint *)((device const uchar *)up_qz + ulong(le) * p.u_qz_stride);
	device const int   *u_gi  = (device const int *)((device const uchar *)up_gi + ulong(le) * p.u_gi_stride);

	const float g = dot_awq_gptq_simd(xt, g_qw, g_sc, g_qz, g_gi,
					  r, p.K, p.g_R, p.g_kind, p.g_bits,
					  p.g_group_size, p.g_n_groups, p.g_scale_dtype,
					  p.g_has_qzeros, p.g_zero_plus_one, p.g_has_g_idx, lane);
	const float u = dot_awq_gptq_simd(xt, u_qw, u_sc, u_qz, u_gi,
					  ur, p.K, p.u_R, p.u_kind, p.u_bits,
					  p.u_group_size, p.u_n_groups, p.u_scale_dtype,
					  p.u_has_qzeros, p.u_zero_plus_one, p.u_has_g_idx, lane);
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.R) + ulong(r)] = silu_f32(g) * u;
}

/* -------------------------------------------------------------------------- */
/* 4. moe_down_weighted_reduce_awq_gptq: MoE down projection + weighted sum   */
/*    Grid: (ceil(R / 4), n_tokens, 1) TGs, 128 threads                       */
/* -------------------------------------------------------------------------- */

kernel void moe_down_weighted_reduce_awq_gptq(device const float           *moe_act        [[buffer(0)]],
					      device const uint            *down_qw        [[buffer(1)]],
					      device const uchar           *down_s         [[buffer(2)]],
					      device const uint            *down_qz        [[buffer(3)]],
					      device const int             *down_gi        [[buffer(4)]],
					      device const int             *expert_ids     [[buffer(5)]],
					      device const float           *expert_weights [[buffer(6)]],
					      device float                 *out            [[buffer(7)]],
					      constant MetalAwqGptqMoeParams &p            [[buffer(8)]],
					      uint2 tgid                                   [[threadgroup_position_in_grid]],
					      uint  sg                                     [[simdgroup_index_in_threadgroup]],
					      uint  lane                                   [[thread_index_in_simdgroup]],
					      uint  n_sg                                   [[simdgroups_per_threadgroup]])
{
	const uint r = tgid.x * n_sg + sg;
	const uint t = tgid.y;
	if (r >= p.R || t >= p.n_tokens)
		return;

	float acc = 0.0f;
	for (uint s = 0u; s < p.top_k; s++) {
		const ulong tk  = ulong(t) * ulong(p.top_k) + ulong(s);
		const int   eid = expert_ids[tk];
		if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
			continue;
		const uint le = uint(eid) - p.exp_start;
		device const float *act  = moe_act + tk * ulong(p.K);
		device const uint  *d_qw = (device const uint *)((device const uchar *)down_qw + ulong(le) * p.g_w_stride);
		device const uchar *d_sc = down_s + ulong(le) * p.g_s_stride;
		device const uint  *d_qz = (device const uint *)((device const uchar *)down_qz + ulong(le) * p.g_qz_stride);
		device const int   *d_gi = (device const int *)((device const uchar *)down_gi + ulong(le) * p.g_gi_stride);

		const float dv = dot_awq_gptq_simd(act, d_qw, d_sc, d_qz, d_gi,
						   r, p.K, p.g_R, p.g_kind, p.g_bits,
						   p.g_group_size, p.g_n_groups, p.g_scale_dtype,
						   p.g_has_qzeros, p.g_zero_plus_one, p.g_has_g_idx, lane);
		acc = fma(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[ulong(t) * ulong(p.R) + ulong(r)] = acc;
}

/* -------------------------------------------------------------------------- */
/* 5. Metal 3.1 simdgroup_matrix GEMM: matmul_awq_gptq_mma                    */
/*    Grid: (ceil(R / 64), ceil(n_tokens / 32), 1) TGs, 128 threads           */
/* -------------------------------------------------------------------------- */

inline void matmul_awq_gptq_mma_impl(device const float                *X,
				     device const uint                 *qweight,
				     device const uchar                *scales,
				     device const uint                 *qzeros,
				     device const int                  *g_idx,
				     device const float                *bias,
				     device float                      *Y,
				     constant MetalAwqGptqMatmulParams &p,
				     threadgroup float                 *sh_C,
				     uint2                              tgid,
				     uint                               tid,
				     uint                               sg)
{
	const uint n0 = tgid.x * MMA_BN;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;

	threadgroup half *sh_A = (threadgroup half *)sh_C;
	threadgroup half *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, X, m0, k0, p.n_tokens, p.K, tid);
		awq_gptq_load_b_tile<half, MMA_LD>(sh_B, qweight, scales, qzeros, g_idx,
						   n0, n_valid, k0, p.K, p.R, p.kind, p.bits,
						   p.group_size, p.n_groups, p.scale_dtype,
						   p.has_qzeros, p.zero_plus_one, p.has_g_idx, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, Y, bias, p.has_bias, acc, m0, n0, p.n_tokens, p.R,
				 sg_m, sg_n, tid);
}

kernel void matmul_awq_gptq_mma(device const float                *X       [[buffer(0)]],
				device const uint                 *qweight [[buffer(1)]],
				device const uchar                *scales  [[buffer(2)]],
				device const uint                 *qzeros  [[buffer(3)]],
				device const int                  *g_idx   [[buffer(4)]],
				device const float                *bias    [[buffer(5)]],
				device float                      *Y       [[buffer(6)]],
				constant MetalAwqGptqMatmulParams &p       [[buffer(7)]],
				uint2 tgid                                 [[threadgroup_position_in_grid]],
				uint  tid                                  [[thread_index_in_threadgroup]],
				uint  sg                                   [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_mem[MMA_SMEM_FLOATS];
	matmul_awq_gptq_mma_impl(X, qweight, scales, qzeros, g_idx, bias, Y, p, sh_mem,
				 tgid, tid, sg);
}

/* -------------------------------------------------------------------------- */
/* 6. Token-grouped AWQ/GPTQ MoE GEMMs (indirect dispatch, <= 32 rows / TG):  */
/*    moe_grouped_gate_up_swiglu_awq_gptq_mma  Grid: (ceil(d_ff / 64), tiles) */
/*    moe_grouped_down_awq_gptq_mma            Grid: (ceil(d_mod / 64), tiles)*/
/* -------------------------------------------------------------------------- */

inline void moe_grouped_gate_up_awq_gptq_mma_impl(device const float                    *sorted_x,
						  device const uint                     *gate_qw,
						  device const uchar                    *gate_s,
						  device const uint                     *gate_qz,
						  device const int                      *gate_gi,
						  device const uint                     *up_qw,
						  device const uchar                    *up_s,
						  device const uint                     *up_qz,
						  device const int                      *up_gi,
						  device const MetalMoeTileDesc         *tile_map,
						  device float                          *sorted_act,
						  constant MetalMoeGroupedAwqGptqParams &p,
						  threadgroup float                     *sh_mem,
						  uint2                                  tgid,
						  uint                                   tid,
						  uint                                   sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup half *sh_A  = (threadgroup half *)sh_mem;
	threadgroup half *sh_Bg = sh_A + MMA_BM * MMA_LD;
	threadgroup half *sh_Bu = sh_Bg + MMA_BN * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	const uint ur0     = (p.fused_gate_up != 0u) ? (p.R + n0) : n0;

	device const float *Xt    = sorted_x + ulong(td.m_start) * ulong(p.K);
	device const uint  *g_qw  = (device const uint *)((device const uchar *)gate_qw + ulong(td.local_exp) * p.g_w_stride);
	device const uchar *g_sc  = gate_s + ulong(td.local_exp) * p.g_s_stride;
	device const uint  *g_qz  = (device const uint *)((device const uchar *)gate_qz + ulong(td.local_exp) * p.g_qz_stride);
	device const int   *g_gi  = (device const int *)((device const uchar *)gate_gi + ulong(td.local_exp) * p.g_gi_stride);

	device const uint  *u_qw  = (device const uint *)((device const uchar *)up_qw + ulong(td.local_exp) * p.u_w_stride);
	device const uchar *u_sc  = up_s + ulong(td.local_exp) * p.u_s_stride;
	device const uint  *u_qz  = (device const uint *)((device const uchar *)up_qz + ulong(td.local_exp) * p.u_qz_stride);
	device const int   *u_gi  = (device const int *)((device const uchar *)up_gi + ulong(td.local_exp) * p.u_gi_stride);

	simdgroup_float8x8 acc_g[2][4];
	simdgroup_float8x8 acc_u[2][4];
	metal_mma_zero_acc(acc_g);
	metal_mma_zero_acc(acc_u);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		awq_gptq_load_b_tile<half, MMA_LD>(sh_Bg, g_qw, g_sc, g_qz, g_gi,
						   n0, n_valid, k0, p.K, p.g_R, p.g_kind, p.g_bits,
						   p.g_group_size, p.g_n_groups, p.g_scale_dtype,
						   p.g_has_qzeros, p.g_zero_plus_one, p.g_has_g_idx, tid);
		awq_gptq_load_b_tile<half, MMA_LD>(sh_Bu, u_qw, u_sc, u_qz, u_gi,
						   ur0, n_valid, k0, p.K, p.u_R, p.u_kind, p.u_bits,
						   p.u_group_size, p.u_n_groups, p.u_scale_dtype,
						   p.u_has_qzeros, p.u_zero_plus_one, p.u_has_g_idx, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep2<half>(sh_A, sh_Bg, sh_Bu, acc_g, acc_u, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_swiglu_store(sh_mem, sorted_act + ulong(td.m_start) * ulong(p.R),
					acc_g, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

kernel void moe_grouped_gate_up_swiglu_awq_gptq_mma(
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
		uint  tid                                         [[thread_index_in_threadgroup]],
		uint  sg                                          [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_mem[MMA_SMEM_GATE_UP_FLOATS];
	moe_grouped_gate_up_awq_gptq_mma_impl(sorted_x, gate_qw, gate_s, gate_qz, gate_gi,
					      up_qw, up_s, up_qz, up_gi, tile_map,
					      sorted_act, p, sh_mem, tgid, tid, sg);
}

inline void moe_grouped_down_awq_gptq_mma_impl(device const float                    *sorted_act,
					       device const uint                     *down_qw,
					       device const uchar                    *down_s,
					       device const uint                     *down_qz,
					       device const int                      *down_gi,
					       device const MetalMoeTileDesc         *tile_map,
					       device float                          *sorted_out,
					       constant MetalMoeGroupedAwqGptqParams &p,
					       threadgroup float                     *sh_C,
					       uint2                                  tgid,
					       uint                                   tid,
					       uint                                   sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup half *sh_A = (threadgroup half *)sh_C;
	threadgroup half *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);

	device const float *Xt   = sorted_act + ulong(td.m_start) * ulong(p.K);
	device const uint  *d_qw = (device const uint *)((device const uchar *)down_qw + ulong(td.local_exp) * p.g_w_stride);
	device const uchar *d_sc = down_s + ulong(td.local_exp) * p.g_s_stride;
	device const uint  *d_qz = (device const uint *)((device const uchar *)down_qz + ulong(td.local_exp) * p.g_qz_stride);
	device const int   *d_gi = (device const int *)((device const uchar *)down_gi + ulong(td.local_exp) * p.g_gi_stride);

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<half>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		awq_gptq_load_b_tile<half, MMA_LD>(sh_B, d_qw, d_sc, d_qz, d_gi,
						   n0, n_valid, k0, p.K, p.g_R, p.g_kind, p.g_bits,
						   p.g_group_size, p.g_n_groups, p.g_scale_dtype,
						   p.g_has_qzeros, p.g_zero_plus_one, p.g_has_g_idx, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<half>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, sorted_out + ulong(td.m_start) * ulong(p.R), sorted_out, 0u,
				 acc, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

kernel void moe_grouped_down_awq_gptq_mma(
		device const float                    *sorted_act [[buffer(0)]],
		device const uint                     *down_qw    [[buffer(1)]],
		device const uchar                    *down_s     [[buffer(2)]],
		device const uint                     *down_qz    [[buffer(3)]],
		device const int                      *down_gi    [[buffer(4)]],
		device const MetalMoeTileDesc         *tile_map   [[buffer(5)]],
		device float                          *sorted_out [[buffer(6)]],
		constant MetalMoeGroupedAwqGptqParams &p          [[buffer(7)]],
		uint2 tgid                                        [[threadgroup_position_in_grid]],
		uint  tid                                         [[thread_index_in_threadgroup]],
		uint  sg                                          [[simdgroup_index_in_threadgroup]])
{
	threadgroup float sh_mem[MMA_SMEM_FLOATS];
	moe_grouped_down_awq_gptq_mma_impl(sorted_act, down_qw, down_s, down_qz, down_gi,
					   tile_map, sorted_out, p, sh_mem, tgid, tid, sg);
}

#endif /* CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_AWQ_GPTQ_METAL */
