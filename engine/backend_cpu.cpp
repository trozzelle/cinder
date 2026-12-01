/*
 * Cinder Stage 2b.1 / 2b.2: engine/backend_cpu.cpp
 *
 * Exact FP32 reference implementation of ComputeBackend serving as the
 * offline numerical oracle for MetalBackend and HipBackend across:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 dense & MoE (hybrid Gated DeltaNet + gated FullAttn + MoE)
 *   - Qwen3.8-Flash-Next / qwen4exp (mHC + QSA + PLE + MoE + GDN sigmoid + MTP)
 *   - GGML quantization formats:
 *     F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL
 *   - Heterogeneous MoE expert-split, zero-replay recurrent history ring,
 *     and native 1-layer MTP (nextn) drafting.
 */

#include "backend.h"
#include "ggml_dequant.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder {
namespace {

inline float silu_f32(float x)
{
	return x / (1.0f + std::expf(-x));
}

inline float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + std::expf(-x));
}

inline uint64_t kv_pool_row_offset(uint32_t phys_blk,
				   uint32_t kvh,
				   uint32_t off_in_blk,
				   uint32_t n_kv_heads,
				   size_t row_bytes)
{
	return (static_cast<uint64_t>(phys_blk) * n_kv_heads + kvh) *
		       (static_cast<uint64_t>(kKvBlockSize) * row_bytes) +
	       static_cast<uint64_t>(off_in_blk) * row_bytes;
}

inline void quantize_kv_row(KvCacheType t, const float *src, uint8_t *dst, uint32_t hd)
{
	switch (t) {
	case KvCacheType::F16:
		for (uint32_t i = 0u; i < hd; i++)
			write_u16_le(dst + static_cast<size_t>(i) * 2u, f32_to_f16(src[i]));
		return;

	case KvCacheType::Q8_0: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const float *x = src + static_cast<size_t>(g) * 32u;
			uint8_t *blk   = dst + static_cast<size_t>(g) * 34u;
			float amax = 0.0f;
			for (uint32_t j = 0u; j < 32u; j++) {
				const float a = std::fabs(x[j]);
				if (a > amax)
					amax = a;
			}
			const float d  = amax / 127.0f;
			const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
			write_u16_le(blk, f32_to_f16(d));
			auto *qs = reinterpret_cast<int8_t *>(blk + 2u);
			for (uint32_t j = 0u; j < 32u; j++) {
				float scaled = x[j] * id;
				if (!std::isfinite(scaled))
					scaled = 0.0f;
				else if (scaled < -127.0f)
					scaled = -127.0f;
				else if (scaled > 127.0f)
					scaled = 127.0f;
				const long q = std::lrintf(scaled);
				qs[j] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
			}
		}
		return;
	}

	case KvCacheType::Q4_0: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const float *x = src + static_cast<size_t>(g) * 32u;
			uint8_t *blk   = dst + static_cast<size_t>(g) * 18u;
			float amax = 0.0f;
			float amax_signed = 0.0f;
			for (uint32_t j = 0u; j < 32u; j++) {
				const float a = std::fabs(x[j]);
				if (a > amax) {
					amax = a;
					amax_signed = x[j];
				}
			}
			const float d  = amax_signed / -8.0f;
			const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
			write_u16_le(blk, f32_to_f16(d));
			uint8_t *qs = blk + 2u;
			for (uint32_t j = 0u; j < 16u; j++) {
				const float f0 = x[j] * id + 8.5f;
				const float f1 = x[j + 16u] * id + 8.5f;
				const int lo = !(f0 > 0.0f) ? 0 : ((f0 >= 15.0f) ? 15 : static_cast<int>(f0));
				const int hi = !(f1 > 0.0f) ? 0 : ((f1 >= 15.0f) ? 15 : static_cast<int>(f1));
				qs[j] = static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
			}
		}
		return;
	}
	}
}

inline float dot_kv_row(KvCacheType t, const uint8_t *row, const float *q, uint32_t hd)
{
	float sum = 0.0f;
	switch (t) {
	case KvCacheType::F16:
		for (uint32_t i = 0u; i < hd; i++)
			sum += q[i] * f16_to_f32(read_u16_le(row + static_cast<size_t>(i) * 2u));
		return sum;

	case KvCacheType::Q8_0: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 34u;
			const float d = f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			const float *qg = q + static_cast<size_t>(g) * 32u;
			float bsum = 0.0f;
			for (uint32_t j = 0u; j < 32u; j++)
				bsum += qg[j] * static_cast<float>(qs[j]);
			sum += d * bsum;
		}
		return sum;
	}

	case KvCacheType::Q4_0: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			const float *qg = q + static_cast<size_t>(g) * 32u;
			float bsum = 0.0f;
			for (uint32_t j = 0u; j < 16u; j++) {
				const int q0 = static_cast<int>(qs[j] & 0x0Fu) - 8;
				const int q1 = static_cast<int>(qs[j] >> 4) - 8;
				bsum += qg[j] * static_cast<float>(q0) +
					qg[j + 16u] * static_cast<float>(q1);
			}
			sum += d * bsum;
		}
		return sum;
	}
	}
	return 0.0f;
}

inline void axpy_kv_row(KvCacheType t, const uint8_t *row, float w, float *acc, uint32_t hd)
{
	switch (t) {
	case KvCacheType::F16:
		for (uint32_t i = 0u; i < hd; i++)
			acc[i] += w * f16_to_f32(read_u16_le(row + static_cast<size_t>(i) * 2u));
		return;

	case KvCacheType::Q8_0: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 34u;
			const float wd = w * f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			float *ag = acc + static_cast<size_t>(g) * 32u;
			for (uint32_t j = 0u; j < 32u; j++)
				ag[j] += wd * static_cast<float>(qs[j]);
		}
		return;
	}

	case KvCacheType::Q4_0: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 18u;
			const float wd = w * f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			float *ag = acc + static_cast<size_t>(g) * 32u;
			for (uint32_t j = 0u; j < 16u; j++) {
				const int q0 = static_cast<int>(qs[j] & 0x0Fu) - 8;
				const int q1 = static_cast<int>(qs[j] >> 4) - 8;
				ag[j]       += wd * static_cast<float>(q0);
				ag[j + 16u] += wd * static_cast<float>(q1);
			}
		}
		return;
	}
	}
}

float dot_quant_row(GgmlType type, const uint8_t *row_ptr, const float *x, uint64_t ne0)
{
	float sum = 0.0f;

	switch (type) {
	case GgmlType::F32: {
		for (uint64_t i = 0; i < ne0; i++) {
			float w = 0.0f;
			std::memcpy(&w, row_ptr + i * sizeof(float), sizeof(float));
			sum += x[i] * w;
		}
		return sum;
	}

	case GgmlType::F16:
		for (uint64_t i = 0; i < ne0; i++)
			sum += x[i] * f16_to_f32(read_u16_le(row_ptr + i * 2u));
		return sum;

	case GgmlType::BF16:
		for (uint64_t i = 0; i < ne0; i++)
			sum += x[i] * bf16_to_f32(read_u16_le(row_ptr + i * 2u));
		return sum;

	case GgmlType::Q4_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			const float *xb = x + b * 32u;
			float bsum = 0.0f;
			for (int l = 0; l < 16; l++) {
				const int q0 = static_cast<int>(qs[l] & 0x0Fu) - 8;
				const int q1 = static_cast<int>(qs[l] >> 4) - 8;
				bsum += xb[l] * static_cast<float>(q0) +
					xb[l + 16] * static_cast<float>(q1);
			}
			sum += d * bsum;
		}
		return sum;
	}

	case GgmlType::Q5_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 22u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t *qs = blk + 6u;
			const float *xb = x + b * 32u;
			float bsum = 0.0f;
			for (int l = 0; l < 16; l++) {
				const uint32_t xh0 = ((qh >> l) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (l + 16)) & 1u) << 4;
				const int q0 = static_cast<int>((qs[l] & 0x0Fu) | xh0) - 16;
				const int q1 = static_cast<int>((qs[l] >> 4) | xh1) - 16;
				bsum += xb[l] * static_cast<float>(q0) +
					xb[l + 16] * static_cast<float>(q1);
			}
			sum += d * bsum;
		}
		return sum;
	}

	case GgmlType::Q5_1: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 24u;
			const float d = f16_to_f32(read_u16_le(blk));
			const float m = f16_to_f32(read_u16_le(blk + 2u));
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t *qs = blk + 8u;
			const float *xb = x + b * 32u;
			for (int l = 0; l < 16; l++) {
				const uint32_t xh0 = ((qh >> l) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (l + 16)) & 1u) << 4;
				const uint32_t q0 = (qs[l] & 0x0Fu) | xh0;
				const uint32_t q1 = (qs[l] >> 4) | xh1;
				sum += xb[l] * (d * static_cast<float>(q0) + m) +
				       xb[l + 16] * (d * static_cast<float>(q1) + m);
			}
		}
		return sum;
	}

	case GgmlType::IQ4_NL: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			const float *xb = x + b * 32u;
			float bsum = 0.0f;
			for (int l = 0; l < 16; l++) {
				bsum += xb[l] * static_cast<float>(kvalues_iq4nl[qs[l] & 0x0Fu]) +
					xb[l + 16] * static_cast<float>(kvalues_iq4nl[qs[l] >> 4]);
			}
			sum += d * bsum;
		}
		return sum;
	}

	case GgmlType::Q8_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 34u;
			const float d = f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			const float *xb = x + b * 32u;
			float bsum = 0.0f;
			for (int i = 0; i < 32; i++)
				bsum += xb[i] * static_cast<float>(qs[i]);
			sum += d * bsum;
		}
		return sum;
	}

	case GgmlType::Q4_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 144u;
			const float d    = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;
			const float *xb = x + b * 256u;

			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2 * j,     scales, sc0, m0);
				get_scale_min_k4(2 * j + 1, scales, sc1, m1);
				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);
				const uint8_t *q = qs + j * 32;
				const float *xj = xb + j * 64;

				for (int l = 0; l < 32; l++)
					sum += xj[l] * (d1 * static_cast<float>(q[l] & 0x0Fu) - min1);
				for (int l = 0; l < 32; l++)
					sum += xj[32 + l] * (d2 * static_cast<float>(q[l] >> 4) - min2);
			}
		}
		return sum;
	}

	case GgmlType::Q5_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk    = row_ptr + b * 176u;
			const float d         = f16_to_f32(read_u16_le(blk));
			const float dmin      = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh     = blk + 16u;
			const uint8_t *qs     = blk + 48u;
			const float *xb = x + b * 256u;

			uint8_t u1 = 1u;
			uint8_t u2 = 2u;
			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2 * j,     scales, sc0, m0);
				get_scale_min_k4(2 * j + 1, scales, sc1, m1);
				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);
				const uint8_t *q = qs + j * 32;
				const float *xj = xb + j * 64;

				for (int l = 0; l < 32; l++) {
					const uint8_t q1 = static_cast<uint8_t>((q[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
					sum += xj[l] * (d1 * static_cast<float>(q1) - min1);
				}
				for (int l = 0; l < 32; l++) {
					const uint8_t q2 = static_cast<uint8_t>((q[l] >> 4) + ((qh[l] & u2) ? 16u : 0u));
					sum += xj[32 + l] * (d2 * static_cast<float>(q2) - min2);
				}
				u1 <<= 2;
				u2 <<= 2;
			}
		}
		return sum;
	}

	case GgmlType::Q6_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 210u;
			const uint8_t *ql = blk;
			const uint8_t *qh = blk + 128u;
			const auto *sc = reinterpret_cast<const int8_t *>(blk + 192u);
			const float d = f16_to_f32(read_u16_le(blk + 208u));
			const float *xb = x + b * 256u;

			for (int n = 0; n < 2; n++) {
				const uint8_t *qlp = ql + n * 64;
				const uint8_t *qhp = qh + n * 32;
				const int8_t  *scp = sc + n * 8;
				const float   *xn  = xb + n * 128;

				for (int l = 0; l < 32; l++) {
					const int is = l / 16;
					const int q1 = static_cast<int>((qlp[l + 0] & 0x0Fu) |
									(((qhp[l] >> 0) & 3u) << 4)) - 32;
					const int q2 = static_cast<int>((qlp[l + 32] & 0x0Fu) |
									(((qhp[l] >> 2) & 3u) << 4)) - 32;
					const int q3 = static_cast<int>((qlp[l + 0] >> 4) |
									(((qhp[l] >> 4) & 3u) << 4)) - 32;
					const int q4 = static_cast<int>((qlp[l + 32] >> 4) |
									(((qhp[l] >> 6) & 3u) << 4)) - 32;

					sum += xn[l + 0]  * (d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1));
					sum += xn[l + 32] * (d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2));
					sum += xn[l + 64] * (d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3));
					sum += xn[l + 96] * (d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4));
				}
			}
		}
		return sum;
	}

	case GgmlType::MLX_Q4_G32:
	case GgmlType::MLX_Q4_G64:
	case GgmlType::MLX_Q4_G128: {
		const uint32_t gs = ggml_block_size(type);
		const size_t blk_bytes = ggml_type_size(type);
		const uint32_t n_words = gs / 8u;
		const uint64_t nb = ne0 / gs;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * blk_bytes;
			float sc = 0.0f, bi = 0.0f;
			std::memcpy(&sc, blk, 4u);
			std::memcpy(&bi, blk + 4u, 4u);
			const float *xb = x + b * gs;
			float acc_q = 0.0f;
			float acc_x = 0.0f;
			for (uint32_t w = 0; w < n_words; w++) {
				uint32_t word = 0u;
				std::memcpy(&word, blk + 8u + w * 4u, 4u);
				const float *xw = xb + w * 8u;
				for (uint32_t j = 0; j < 8u; j++) {
					uint32_t q = (word >> (j * 4u)) & 0xFu;
					acc_q += xw[j] * static_cast<float>(q);
					acc_x += xw[j];
				}
			}
			sum += sc * acc_q + bi * acc_x;
		}
		return sum;
	}

	case GgmlType::MLX_Q8_G32:
	case GgmlType::MLX_Q8_G64:
	case GgmlType::MLX_Q8_G128: {
		const uint32_t gs = ggml_block_size(type);
		const size_t blk_bytes = ggml_type_size(type);
		const uint32_t n_words = gs / 4u;
		const uint64_t nb = ne0 / gs;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * blk_bytes;
			float sc = 0.0f, bi = 0.0f;
			std::memcpy(&sc, blk, 4u);
			std::memcpy(&bi, blk + 4u, 4u);
			const float *xb = x + b * gs;
			float acc_q = 0.0f;
			float acc_x = 0.0f;
			for (uint32_t w = 0; w < n_words; w++) {
				uint32_t word = 0u;
				std::memcpy(&word, blk + 8u + w * 4u, 4u);
				const float *xw = xb + w * 4u;
				for (uint32_t j = 0; j < 4u; j++) {
					uint32_t q = (word >> (j * 8u)) & 0xFFu;
					acc_q += xw[j] * static_cast<float>(q);
					acc_x += xw[j];
				}
			}
			sum += sc * acc_q + bi * acc_x;
		}
		return sum;
	}

	default:
		return 0.0f;
	}
}

inline TensorView slice_matrix_rows(const TensorView &mat, uint64_t row_off, uint64_t n_rows)
{
	const size_t row_bytes = ggml_row_nbytes(mat.type, mat.dims[0]);
	TensorView v{};
	v.type    = mat.type;
	v.ndims   = 2u;
	v.dims[0] = mat.dims[0];
	v.dims[1] = n_rows;
	v.dims[2] = 1u;
	v.dims[3] = 1u;
	v.data    = mat.data + static_cast<size_t>(row_off) * row_bytes;
	v.nbytes  = static_cast<size_t>(n_rows) * row_bytes;
	return v;
}

inline TensorView expert_slice_2d(const TensorView &t3d,
				  uint32_t expert_idx,
				  uint64_t row_off = 0u,
				  uint64_t n_rows = 0u)
{
	const uint64_t K = t3d.dims[0];
	const uint64_t R = t3d.dims[1];
	const uint64_t rows = (n_rows > 0u) ? n_rows : R;
	const size_t row_bytes = ggml_row_nbytes(t3d.type, K);
	const size_t exp_bytes = static_cast<size_t>(R) * row_bytes;
	TensorView v{};
	v.type    = t3d.type;
	v.ndims   = 2u;
	v.dims[0] = K;
	v.dims[1] = rows;
	v.dims[2] = 1u;
	v.dims[3] = 1u;
	v.data    = t3d.data + static_cast<size_t>(expert_idx) * exp_bytes +
		    static_cast<size_t>(row_off) * row_bytes;
	v.nbytes  = static_cast<size_t>(rows) * row_bytes;
	return v;
}
/* -------------------------------------------------------------------------- */
/* Lightweight persistent worker pool for deterministic row-parallel matmul   */
/* -------------------------------------------------------------------------- */

class SimplePool {
public:
	explicit SimplePool(uint32_t n_threads)
	{
		if (n_threads <= 1u)
			return;
		workers_.reserve(n_threads - 1u);
		for (uint32_t i = 0; i < n_threads - 1u; i++) {
			workers_.emplace_back([this, tid = i + 1u, total = n_threads]() {
				worker_loop(tid, total);
			});
		}
	}

	~SimplePool()
	{
		{
			std::lock_guard<std::mutex> lk(mu_);
			stop_ = true;
			gen_++;
		}
		cv_start_.notify_all();
		for (auto &t : workers_) {
			if (t.joinable())
				t.join();
		}
	}

	SimplePool(const SimplePool &) = delete;
	SimplePool &operator=(const SimplePool &) = delete;

	void parallel_rows(uint32_t n_rows, const std::function<void(uint32_t, uint32_t)> &fn)
	{
		const uint32_t total = static_cast<uint32_t>(workers_.size()) + 1u;
		if (total <= 1u || n_rows < 256u) {
			fn(0u, n_rows);
			return;
		}

		{
			std::lock_guard<std::mutex> lk(mu_);
			cur_fn_   = &fn;
			cur_rows_ = n_rows;
			pending_  = static_cast<uint32_t>(workers_.size());
			gen_++;
		}
		cv_start_.notify_all();

		const uint32_t r0 = 0u;
		const uint32_t r1 = n_rows / total;
		if (r1 > r0)
			fn(r0, r1);

		std::unique_lock<std::mutex> lk(mu_);
		cv_done_.wait(lk, [this]() { return pending_ == 0u; });
		cur_fn_ = nullptr;
	}

private:
	void worker_loop(uint32_t tid, uint32_t total)
	{
		uint64_t seen = 0u;
		for (;;) {
			const std::function<void(uint32_t, uint32_t)> *fn = nullptr;
			uint32_t n_rows = 0u;
			{
				std::unique_lock<std::mutex> lk(mu_);
				cv_start_.wait(lk, [this, seen]() { return stop_ || gen_ != seen; });
				if (stop_)
					return;
				seen   = gen_;
				fn     = cur_fn_;
				n_rows = cur_rows_;
			}

			const uint32_t r0 = static_cast<uint32_t>(
				(static_cast<uint64_t>(n_rows) * tid) / total);
			const uint32_t r1 = static_cast<uint32_t>(
				(static_cast<uint64_t>(n_rows) * (tid + 1u)) / total);
			if (fn && r1 > r0)
				(*fn)(r0, r1);

			{
				std::lock_guard<std::mutex> lk(mu_);
				pending_--;
				if (pending_ == 0u)
					cv_done_.notify_one();
			}
		}
	}

	std::vector<std::thread> workers_;
	std::mutex               mu_;
	std::condition_variable  cv_start_;
	std::condition_variable  cv_done_;
	bool                     stop_     = false;
	uint64_t                 gen_      = 0u;
	uint32_t                 pending_  = 0u;
	uint32_t                 cur_rows_ = 0u;
	const std::function<void(uint32_t, uint32_t)> *cur_fn_ = nullptr;
};

/* -------------------------------------------------------------------------- */
/* Layer weight and state structures                                          */
/* -------------------------------------------------------------------------- */

struct CpuHcBlock {
	std::vector<float> norm_w;  /* [hc_mult * d_model] */
	TensorView         down;    /* [hc_mult * d_model, hc_low_rank] */
	TensorView         up;      /* [hc_low_rank, hc_mult * d_model] */
	TensorView         inject;  /* [hc_mult * d_model, hc_mult] (unused on head) */
	bool               has_inject = false;
};

struct CpuLayerWeights {
	LayerKind kind       = LayerKind::FullAttention;
	bool      uses_mhc   = false;
	bool      is_moe     = false;
	bool      has_ple    = false;
	uint32_t  ple_idx    = 0u; /* index into cfg.ple_layers */
	bool      has_qsa    = false;
	uint32_t  qsa_kpool  = 0u;

	/* Standard RMSNorm weights (when !uses_mhc) */
	std::vector<float> attn_norm_w;
	std::vector<float> ffn_norm_w;

	/* mHC weights (when uses_mhc) */
	CpuHcBlock hc_attn;
	CpuHcBlock hc_ffn;

	/* PLE weights (when has_ple) */
	TensorView         ple_key;       /* [ple_n_heads * ple_head_dim, hc_mult * d_model] */
	TensorView         ple_value;     /* [ple_n_heads * ple_head_dim, d_model] */
	std::vector<float> ple_norm_key;  /* [hc_mult * d_model] */
	std::vector<float> ple_norm_query;/* [hc_mult * d_model] */
	std::vector<float> ple_norm_conv; /* [hc_mult * d_model] */
	std::vector<float> ple_conv1d_w;  /* [hc_mult * d_model, ple_conv_kernel] */

	/* FullAttention weights */
	TensorView         attn_q;
	TensorView         attn_k;
	TensorView         attn_v;
	TensorView         attn_output;
	std::vector<float> attn_q_bias;
	std::vector<float> attn_k_bias;
	std::vector<float> attn_v_bias;
	std::vector<float> attn_output_bias;
	std::vector<float> attn_q_norm_w;
	std::vector<float> attn_k_norm_w;
	bool               has_output_gate = false;

	/* QSA indexer weights (when has_qsa) */
	TensorView         indexer_q_proj; /* [d_model, indexer_n_heads * indexer_head_dim] */
	TensorView         indexer_k_proj; /* [d_model, indexer_head_dim] */
	std::vector<float> indexer_q_norm; /* [indexer_head_dim] */
	std::vector<float> indexer_k_norm; /* [indexer_head_dim] */

	/* LinearAttention (Qwen3.5/3.6/3.8 Gated DeltaNet) weights */
	TensorView         attn_qkv;
	TensorView         attn_gate;
	TensorView         ssm_alpha;
	TensorView         ssm_beta;
	TensorView         ssm_out;
	std::vector<float> ssm_dt_bias;
	std::vector<float> ssm_a;
	std::vector<float> ssm_conv1d_w; /* [ssm_qkv_dim, ssm_conv_kernel] */
	std::vector<float> ssm_norm_w;   /* [ssm_val_dim] */

	/* Dense SwiGLU FFN (when !is_moe) */
	TensorView ffn_gate;
	TensorView ffn_up;
	TensorView ffn_down;

	/* MoE FFN (when is_moe) */
	TensorView ffn_gate_inp;      /* [d_model, n_experts] */
	TensorView ffn_gate_exps;     /* [d_model, d_ff_expert, n_experts] */
	TensorView ffn_up_exps;       /* [d_model, d_ff_expert, n_experts] */
	TensorView ffn_gate_up_exps;  /* [d_model, 2 * d_ff_expert, n_experts] */
	bool       fused_gate_up_exps = false;
	TensorView ffn_down_exps;     /* [d_ff_expert, d_model, n_experts] */
	uint32_t   d_ff_expert        = 0u;

	/* MoE Shared Expert */
	bool               has_shared_expert = false;
	std::vector<float> ffn_gate_inp_shexp; /* [d_model] */
	TensorView         ffn_gate_shexp;     /* [d_model, d_ff_shared] */
	TensorView         ffn_up_shexp;       /* [d_model, d_ff_shared] */
	TensorView         ffn_down_shexp;     /* [d_ff_shared, d_model] */
	uint32_t           d_ff_shared         = 0u;
};

struct CpuPagedKvLayer {
	/* Head-major paged KV pools: [num_blocks, n_kv_heads, kKvBlockSize, row_bytes] */
	std::vector<uint8_t> k_pool;
	std::vector<uint8_t> v_pool;
};

struct CpuLayerState {
	/* Contiguous FP16 KV cache (used ONLY by slot-0-only mtp_state_) */
	std::vector<uint16_t> k_cache;
	std::vector<uint16_t> v_cache;

	/* QSA indexer caches */
	std::vector<float> idx_k_raw;  /* [max_seq_len, indexer_head_dim] */
	std::vector<float> idx_k_pool; /* [max_seq_len / kpool, indexer_head_dim] */

	/* LinearAttention FP32 rolling conv1d + DeltaNet S state */
	std::vector<float> conv_state;      /* [ssm_qkv_dim, ssm_conv_kernel - 1] */
	std::vector<float> delta_s;         /* [ssm_val_heads, ssm_key_dim, ssm_val_dim] */
	std::vector<float> snap_conv_state;
	std::vector<float> snap_delta_s;

	/* PLE dilated causal conv1d rolling state */
	std::vector<float> ple_conv_state;      /* [hc_dim, (ple_conv_kernel - 1) * ple_ngram_size] */
	std::vector<float> snap_ple_conv_state;

	/* Zero-replay per-token recurrent state ring (K + 1 slots) */
	std::vector<std::vector<float>> hist_conv_state;
	std::vector<std::vector<float>> hist_delta_s;
	std::vector<std::vector<float>> hist_ple_conv;
	uint32_t hist_ssm_cursor = 0u;
	uint32_t hist_ple_cursor = 0u;
};

/* -------------------------------------------------------------------------- */
/* CpuRefBackend implementation                                               */
/* -------------------------------------------------------------------------- */

class CpuRefBackend final : public ComputeBackend {
public:
	CpuRefBackend()
	{
		uint32_t hw = std::thread::hardware_concurrency();
		if (hw == 0u)
			hw = 1u;
		if (hw > 8u)
			hw = 8u;
		pool_ = std::make_unique<SimplePool>(hw);
	}

	~CpuRefBackend() override = default;

	BackendKind kind() const override { return BackendKind::Cpu; }
	std::string device_name() const override { return "CPU FP32 Reference"; }

	int load_model(const ModelStore &store,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head,
		       const ExpertSlice &slice = {}) override
	{
		if (layer_start > layer_end || layer_end > cfg.n_layers)
			return -EINVAL;
		if (cfg.d_model == 0u || cfg.vocab_size == 0u)
			return -EINVAL;
		if (slice.experts_only && !cfg.is_moe())
			return -EINVAL;

		clear_weights();

		cfg_          = cfg;
		layer_start_  = layer_start;
		layer_end_    = layer_end;
		experts_only_ = slice.experts_only;
		exp_start_    = cfg.is_moe() ? std::min(slice.exp_start, cfg.n_experts) : 0u;
		exp_end_      = cfg.is_moe() ? std::min(slice.exp_end, cfg.n_experts) : 0u;
		if (exp_start_ > exp_end_) {
			clear_weights();
			return -EINVAL;
		}

		has_embed_ = load_embed && !experts_only_;
		has_head_  = load_head && !experts_only_;

		int rc = 0;

		/* Load lazy PLE table if any owned layer uses PLE */
		if (!experts_only_ && cfg_.has_ple()) {
			bool owns_ple = false;
			for (uint32_t l = layer_start_; l < layer_end_; l++) {
				if (cfg_.is_ple_layer(l)) {
					owns_ple = true;
					break;
				}
			}
			if (owns_ple) {
				const TensorView *ple = resolve_tensor(store, "per_layer_token_embd.weight");
				if (!ple)
					ple = resolve_tensor(store, "per_layer_tok_embd.weight");
				if (!ple || !ple->data || !ggml_type_supported(ple->type) ||
				    ple->ndims < 2u || ple->dims[0] != cfg_.ple_head_dim) {
					rc = ple ? -EINVAL : -ENOENT;
					goto fail;
				}
				const size_t rb = ggml_row_nbytes(ple->type, ple->dims[0]);
				uint64_t ple_total_bytes = 0u;
				if (rb == 0u ||
				    __builtin_mul_overflow(ple->dims[1], static_cast<uint64_t>(rb), &ple_total_bytes) ||
				    ple_total_bytes > ple->nbytes) {
					rc = -EINVAL;
					goto fail;
				}
				ple_embd_ = *ple;
				has_ple_embd_ = true;

				const TensorView *ps = resolve_tensor(store, "per_layer_token_embd.scale");
				if (!ps)
					ps = resolve_tensor(store, "per_layer_tok_embd.scale");
				if (ps) {
					std::vector<float> sv;
					if (load_tensor_f32(ps, sv) != 0 || sv.empty()) {
						rc = -EINVAL;
						goto fail;
					}
					ple_scale_ = sv[0];
				}
			}
		}

		if (has_embed_) {
			const TensorView *emb = resolve_tensor(store, "token_embd.weight");
			rc = validate_matrix_tensor(emb, cfg_.d_model, cfg_.vocab_size);
			if (rc != 0) {
				rc = emb ? rc : -ENOENT;
				goto fail;
			}
			token_embd_ = *emb;
		}

		if (has_head_) {
			if (cfg_.has_mhc()) {
				rc = load_hc_block(store, "output_hc_", false, output_hc_head_);
				if (rc != 0)
					rc = load_hc_block(store, "hc_head_", false, output_hc_head_);
				if (rc != 0 && !slice.load_mtp)
					goto fail;
			} else {
				const TensorView *onorm = resolve_tensor(store, "output_norm.weight");
				if (onorm) {
					rc = load_tensor_f32(onorm, output_norm_w_);
					if (rc != 0 || output_norm_w_.size() != cfg_.d_model) {
						rc = -EINVAL;
						goto fail;
					}
				} else if (!slice.load_mtp) {
					rc = -ENOENT;
					goto fail;
				}
			}

			const TensorView *head = resolve_tensor(store, "output.weight");
			if (!head && cfg_.tied_embeddings)
				head = resolve_tensor(store, "token_embd.weight");
			if (!head) {
				rc = -ENOENT;
				goto fail;
			}
			rc = validate_matrix_tensor(head, cfg_.d_model, cfg_.vocab_size);
			if (rc != 0)
				goto fail;
			lm_head_ = *head;
		}

		layers_.resize(layer_end_ - layer_start_);
		for (uint32_t l = layer_start_; l < layer_end_; l++) {
			rc = load_layer(store, l, layers_[l - layer_start_], false);
			if (rc != 0)
				goto fail;
		}

		if (slice.load_mtp && !experts_only_) {
			rc = load_mtp_block(store);
			if (rc != 0)
				goto fail;
			has_mtp_ = true;
		}

		return 0;

	fail:
		clear_weights();
		return rc;
	}

	int alloc_state(uint32_t max_seq_len) override
	{
		return alloc_state_slots(max_seq_len, 1u);
	}

	int alloc_state_slots(uint32_t max_seq_len, uint32_t max_slots) override
	{
		KvPoolConfig cfg{};
		cfg.max_seq_len    = max_seq_len;
		cfg.max_slots      = max_slots;
		cfg.kv_pool_tokens = 0u;
		cfg.kv_type_k      = KvCacheType::F16;
		cfg.kv_type_v      = KvCacheType::F16;
		return alloc_state_paged(cfg);
	}

	int alloc_state_paged(const KvPoolConfig &cfg) override
	{
		if (cfg.max_seq_len == 0u || cfg.max_slots == 0u || cfg.max_slots > kMaxBatchSlots)
			return -EINVAL;

		bool owns_full_attn = false;
		if (!experts_only_) {
			for (const auto &lw : layers_) {
				if (lw.kind == LayerKind::FullAttention) {
					owns_full_attn = true;
					break;
				}
			}
		}

		if (!experts_only_ && (owns_full_attn || cfg_.head_dim > 0u)) {
			if (!kv_type_valid_for_head_dim(cfg.kv_type_k, cfg_.head_dim) ||
			    !kv_type_valid_for_head_dim(cfg.kv_type_v, cfg_.head_dim))
				return -EINVAL;
		}

		const size_t k_rb = (cfg_.head_dim > 0u) ? kv_row_bytes(cfg.kv_type_k, cfg_.head_dim) : 0u;
		const size_t v_rb = (cfg_.head_dim > 0u) ? kv_row_bytes(cfg.kv_type_v, cfg_.head_dim) : 0u;

		KvBlockPool new_pool;
		size_t k_pool_bytes = 0u;
		size_t v_pool_bytes = 0u;
		if (owns_full_attn) {
			const uint64_t default_tokens =
				static_cast<uint64_t>(cfg.max_seq_len) * cfg.max_slots;
			const uint64_t pool_tokens = (cfg.kv_pool_tokens > 0u)
							     ? static_cast<uint64_t>(cfg.kv_pool_tokens)
							     : default_tokens;
			const uint64_t num_blocks_u64 = std::max<uint64_t>(
				1u, (pool_tokens + kKvBlockSize - 1u) / kKvBlockSize);
			if (num_blocks_u64 > 0xFFFFFFFFULL)
				return -EINVAL;
			const uint32_t num_blocks = static_cast<uint32_t>(num_blocks_u64);

			uint64_t bh = 0u, bht = 0u, kb = 0u, vb = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(num_blocks),
						   static_cast<uint64_t>(cfg_.n_kv_heads), &bh) ||
			    __builtin_mul_overflow(bh, static_cast<uint64_t>(kKvBlockSize), &bht) ||
			    __builtin_mul_overflow(bht, static_cast<uint64_t>(k_rb), &kb) ||
			    __builtin_mul_overflow(bht, static_cast<uint64_t>(v_rb), &vb) ||
			    kb > std::numeric_limits<size_t>::max() ||
			    vb > std::numeric_limits<size_t>::max())
				return -EINVAL;
			k_pool_bytes = static_cast<size_t>(kb);
			v_pool_bytes = static_cast<size_t>(vb);

			int prc = new_pool.init(cfg.max_slots, cfg.max_seq_len, num_blocks,
						cfg.kv_type_k, cfg.kv_type_v);
			if (prc != 0)
				return prc;
		}

		max_seq_len_   = cfg.max_seq_len;
		has_full_attn_ = owns_full_attn;
		kv_type_k_     = cfg.kv_type_k;
		kv_type_v_     = cfg.kv_type_v;
		k_row_bytes_   = k_rb;
		v_row_bytes_   = v_rb;
		kv_pool_       = std::move(new_pool);

		paged_kv_layers_.clear();
		if (has_full_attn_) {
			paged_kv_layers_.resize(layers_.size());
			for (size_t idx = 0; idx < layers_.size(); idx++) {
				if (layers_[idx].kind == LayerKind::FullAttention) {
					paged_kv_layers_[idx].k_pool.assign(k_pool_bytes, 0u);
					paged_kv_layers_[idx].v_pool.assign(v_pool_bytes, 0u);
				}
			}
		}

		slot_states_.clear();
		slot_states_.resize(cfg.max_slots);
		slot_ple_tok_hist_.clear();
		slot_ple_tok_hist_.resize(cfg.max_slots);

		const int32_t fill_tok = ple_fill_token();
		for (uint32_t s = 0u; s < cfg.max_slots; s++) {
			slot_states_[s].resize(layers_.size());
			if (!experts_only_ && cfg_.has_ple())
				slot_ple_tok_hist_[s].assign(max_seq_len_, fill_tok);
			if (!experts_only_) {
				for (size_t idx = 0; idx < layers_.size(); idx++)
					alloc_layer_state(layers_[idx], slot_states_[s][idx],
							  max_seq_len_, s == 0u, false);
			}
		}

		if (has_mtp_)
			alloc_layer_state(mtp_layer_, mtp_state_, max_seq_len_, false, true);

		if (recurrent_history_enabled_ && recurrent_history_slots_ > 0u)
			(void)set_recurrent_history_mode(true, recurrent_history_slots_);

		return 0;
	}

	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override
	{
		if (n_items == 0u)
			return 0;
		if (experts_only_ || !has_full_attn_)
			return 0;
		return kv_pool_.ensure_batch_blocks(items, n_items);
	}

	int match_and_pin_prefix_blocks(uint32_t slot_id,
					const int32_t *token_ids,
					uint32_t n_tokens,
					uint32_t &matched_tokens_out) override
	{
		matched_tokens_out = 0u;
		if (slot_id >= slot_states_.size())
			return -EINVAL;
		if (n_tokens == 0u || experts_only_ || !has_full_attn_)
			return 0;
		if (!token_ids)
			return -EINVAL;
		matched_tokens_out = kv_pool_.match_and_pin_prefix(slot_id, token_ids, n_tokens);
		return 0;
	}

	int commit_full_kv_blocks(uint32_t slot_id,
				  const int32_t *token_ids,
				  uint32_t pos_start,
				  uint32_t n_tokens) override
	{
		if (slot_id >= slot_states_.size())
			return -EINVAL;
		if (n_tokens == 0u || experts_only_ || !has_full_attn_)
			return 0;
		if (!token_ids || pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
			return -EINVAL;
		kv_pool_.commit_full_blocks(slot_id, token_ids, pos_start, n_tokens);
		return 0;
	}

	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override
	{
		if (experts_only_ || !has_full_attn_ || slot_id >= slot_states_.size())
			return;
		kv_pool_.truncate_slot(slot_id, keep_blocks);
	}

	KvPoolStats kv_pool_stats() const override
	{
		if (experts_only_ || !has_full_attn_)
			return KvPoolStats{};
		return kv_pool_.stats();
	}

	uint32_t max_slots() const override
	{
		return slot_states_.empty() ? 1u : static_cast<uint32_t>(slot_states_.size());
	}

	void reset_slot(uint32_t slot_id) override
	{
		if (slot_id >= slot_states_.size())
			return;
		if (has_full_attn_)
			kv_pool_.free_slot(slot_id);
		reset_slot_non_kv(slot_id);
	}

	void reset_state() override
	{
		if (has_full_attn_)
			kv_pool_.reset_all();
		for (uint32_t s = 0u; s < slot_states_.size(); s++)
			reset_slot_non_kv(s);
		if (slot_states_.empty())
			reset_mtp_state();
	}

	int snapshot_recurrent_state() override
	{
		if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
			return -EINVAL;
		auto &st0 = slot_states_[0];
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			if (layers_[idx].kind == LayerKind::LinearAttention) {
				st0[idx].snap_conv_state = st0[idx].conv_state;
				st0[idx].snap_delta_s    = st0[idx].delta_s;
			}
			if (layers_[idx].has_ple)
				st0[idx].snap_ple_conv_state = st0[idx].ple_conv_state;
		}
		return 0;
	}

	int rollback_recurrent_state() override
	{
		if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
			return -EINVAL;
		auto &st0 = slot_states_[0];
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			if (layers_[idx].kind == LayerKind::LinearAttention) {
				st0[idx].conv_state = st0[idx].snap_conv_state;
				st0[idx].delta_s    = st0[idx].snap_delta_s;
			}
			if (layers_[idx].has_ple)
				st0[idx].ple_conv_state = st0[idx].snap_ple_conv_state;
			st0[idx].hist_ssm_cursor = 0u;
			st0[idx].hist_ple_cursor = 0u;
		}
		return 0;
	}

	int set_recurrent_history_mode(bool enabled, uint32_t max_slots) override
	{
		if (enabled && max_slots == 0u)
			return -EINVAL;
		recurrent_history_enabled_ = enabled;
		recurrent_history_slots_   = enabled ? max_slots : 0u;
		if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
			return 0;

		auto &st0 = slot_states_[0];
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			auto &st = st0[idx];
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
			if (!enabled) {
				st.hist_conv_state.clear();
				st.hist_delta_s.clear();
				st.hist_ple_conv.clear();
				continue;
			}
			if (layers_[idx].kind == LayerKind::LinearAttention) {
				st.hist_conv_state.assign(max_slots, std::vector<float>(st.conv_state.size(), 0.0f));
				st.hist_delta_s.assign(max_slots, std::vector<float>(st.delta_s.size(), 0.0f));
			}
			if (layers_[idx].has_ple) {
				st.hist_ple_conv.assign(max_slots, std::vector<float>(st.ple_conv_state.size(), 0.0f));
			}
		}
		return 0;
	}

	int commit_recurrent_slot(uint32_t slot_idx) override
	{
		if (!recurrent_history_enabled_ || slot_idx >= recurrent_history_slots_ ||
		    slot_states_.empty() || slot_states_[0].size() != layers_.size())
			return -EINVAL;

		auto &st0 = slot_states_[0];
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			auto &st = st0[idx];
			if (layers_[idx].kind == LayerKind::LinearAttention) {
				if (slot_idx < st.hist_conv_state.size() && slot_idx < st.hist_ssm_cursor) {
					st.conv_state = st.hist_conv_state[slot_idx];
					st.delta_s    = st.hist_delta_s[slot_idx];
				}
				st.hist_ssm_cursor = 0u;
			}
			if (layers_[idx].has_ple) {
				if (slot_idx < st.hist_ple_conv.size() && slot_idx < st.hist_ple_cursor)
					st.ple_conv_state = st.hist_ple_conv[slot_idx];
				st.hist_ple_cursor = 0u;
			}
		}
		return 0;
	}

	int set_ple_tokens(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens) override
	{
		return set_ple_tokens_slot(0u, token_ids, pos, n_tokens);
	}

	int set_ple_tokens_slot(uint32_t slot_id,
				const int32_t *token_ids,
				uint32_t pos,
				uint32_t n_tokens) override
	{
		if (n_tokens == 0u)
			return 0;
		if (!token_ids)
			return -EINVAL;
		if (!cfg_.has_ple() || experts_only_)
			return 0;
		if (slot_id >= slot_ple_tok_hist_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		auto &hist = slot_ple_tok_hist_[slot_id];
		if (hist.size() < max_seq_len_)
			hist.resize(max_seq_len_, ple_fill_token());
		std::memcpy(hist.data() + pos, token_ids, static_cast<size_t>(n_tokens) * sizeof(int32_t));
		return 0;
	}

	int set_ple_tokens_batched(const BatchItem *items,
				   const int32_t *token_ids,
				   uint32_t n_items) override
	{
		if (n_items == 0u)
			return 0;
		if (!items || !token_ids)
			return -EINVAL;
		if (!cfg_.has_ple() || experts_only_)
			return 0;
		if (slot_ple_tok_hist_.empty())
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, false);
		if (vrc != 0)
			return vrc;
		for (uint32_t i = 0u; i < n_items; i++) {
			int rc = set_ple_tokens_slot(items[i].slot_id, &token_ids[i], items[i].pos, 1u);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (!has_embed_ || !token_ids || n_tokens == 0u)
			return -EINVAL;

		const size_t d = cfg_.d_model;
		const size_t hc = cfg_.hc_mult;
		const size_t res_dim = cfg_.residual_dim();
		const size_t row_bytes = ggml_row_nbytes(token_embd_.type, d);
		hidden_.resize(static_cast<size_t>(n_tokens) * res_dim);
		h_nextn_tokens_ = 0u;

		for (uint32_t t = 0; t < n_tokens; t++) {
			int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
			const uint8_t *row_ptr = token_embd_.data +
						 static_cast<size_t>(id) * row_bytes;
			float *dst0 = hidden_.data() + static_cast<size_t>(t) * res_dim;
			dequantize_row(token_embd_.type, row_ptr, d, dst0);
			for (size_t c = 1; c < hc; c++)
				std::memcpy(dst0 + c * d, dst0, d * sizeof(float));
		}
		return 0;
	}

	int run_layer_range(uint32_t layer_start,
			    uint32_t layer_end,
			    uint32_t pos,
			    uint32_t n_tokens) override
	{
		return run_layer_range_slot(layer_start, layer_end, 0u, pos, n_tokens);
	}

	int run_layer_range_slot(uint32_t layer_start,
				 uint32_t layer_end,
				 uint32_t slot_id,
				 uint32_t pos,
				 uint32_t n_tokens) override
	{
		if (experts_only_ || slot_id >= slot_states_.size())
			return -EINVAL;
		if (layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end || n_tokens == 0u)
			return -EINVAL;
		if (slot_states_[slot_id].size() != layers_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
			return -EINVAL;

		if (range_has_full_attn(layer_start, layer_end)) {
			int erc = kv_pool_.ensure_slot_blocks(slot_id, pos + n_tokens);
			if (erc != 0)
				return erc;
		}

		std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);
		std::vector<float> block_out(static_cast<size_t>(n_tokens) * d);
		std::vector<float> inject;
		if (layer_start < layer_end)
			h_nextn_tokens_ = 0u;

		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			int rc = run_layer_attn_slot(idx, slot_id, pos, n_tokens,
						     x_norm, block_out, inject);
			if (rc != 0)
				return rc;
			run_layer_post_attn_and_ffn(layers_[idx], n_tokens,
						    x_norm, block_out, inject);
		}

		return 0;
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
		if (n_items == 0u)
			return 0;
		if (experts_only_ || slot_states_.empty())
			return -EINVAL;
		if (layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (vrc != 0)
			return vrc;
		for (uint32_t i = 0u; i < n_items; i++) {
			if (slot_states_[items[i].slot_id].size() != layers_.size())
				return -EINVAL;
		}
		const uint32_t d = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_items) * res_dim)
			return -EINVAL;

		if (range_has_full_attn(layer_start, layer_end)) {
			int erc = kv_pool_.ensure_batch_blocks(items, n_items);
			if (erc != 0)
				return erc;
		}

		std::vector<float> x_norm(static_cast<size_t>(n_items) * d);
		std::vector<float> block_out(static_cast<size_t>(n_items) * d);
		std::vector<float> inject;
		if (layer_start < layer_end)
			h_nextn_tokens_ = 0u;

		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			int rc = run_layer_attn_batched(idx, items, n_items,
							x_norm, block_out, inject);
			if (rc != 0)
				return rc;
			run_layer_post_attn_and_ffn(layers_[idx], n_items,
						    x_norm, block_out, inject);
		}

		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens,
				   bool last_token_only,
				   float *logits_out) override
	{
		if (!has_head_ || !logits_out || n_tokens == 0u)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
			return -EINVAL;

		const uint32_t first_t = last_token_only ? (n_tokens - 1u) : 0u;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		const float *h_src = hidden_.data() + static_cast<size_t>(first_t) * res_dim;

		std::vector<float> normed(static_cast<size_t>(out_tokens) * d);
		if (cfg_.has_mhc()) {
			/* Save pre-head [out_tokens, hc_mult * d_model] for MTP */
			h_nextn_.assign(h_src, h_src + static_cast<size_t>(out_tokens) * res_dim);
			h_nextn_tokens_ = out_tokens;
			run_hc_mix(h_src, output_hc_head_, out_tokens, normed.data(), nullptr);
		} else {
			rmsnorm_rows(h_src, output_norm_w_.data(), normed.data(),
				     out_tokens, d, cfg_.rms_eps);
			/* Save post-output_norm [out_tokens, d_model] for MTP */
			h_nextn_ = normed;
			h_nextn_tokens_ = out_tokens;
		}

		matmul(normed.data(), out_tokens, lm_head_, nullptr, logits_out);
		return 0;
	}

	int write_hidden_to_shared(cinder_metal_buf_t *shared,
				   size_t byte_offset,
				   uint32_t n_tokens,
				   bool wire_f32) override
	{
		if (!shared || n_tokens == 0u)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (hidden_.size() < n_elems)
			return -EINVAL;
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;

		write_floats_wire(static_cast<uint8_t *>(info.cpu_ptr) + byte_offset,
				  hidden_.data(), n_elems, wire_f32);
		return 0;
	}

	int read_hidden_from_shared(cinder_metal_buf_t *shared,
				    size_t byte_offset,
				    uint32_t n_tokens,
				    bool wire_f32) override
	{
		if (!shared || n_tokens == 0u)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;

		hidden_.resize(n_elems);
		read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset,
				 hidden_.data(), n_elems, wire_f32);
		h_nextn_tokens_ = 0u;
		return 0;
	}

	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const override
	{
		if (layer >= cfg_.n_layers)
			return 0u;
		if (cfg_.layer_kind(layer) != LayerKind::FullAttention)
			return cfg_.layer_state_bytes(layer, n_tokens);
		const size_t k_rb = (k_row_bytes_ > 0u) ? k_row_bytes_
							: kv_row_bytes(kv_type_k_, cfg_.head_dim);
		const size_t v_rb = (v_row_bytes_ > 0u) ? v_row_bytes_
							: kv_row_bytes(kv_type_v_, cfg_.head_dim);
		size_t bytes = static_cast<size_t>(n_tokens) * cfg_.n_kv_heads * (k_rb + v_rb);
		if (cfg_.qsa_compress_ratio(layer) > 0u && cfg_.indexer_head_dim > 0u) {
			bytes += static_cast<size_t>(n_tokens) *
				 cfg_.indexer_head_dim * sizeof(float);
		}
		if (cfg_.is_ple_layer(layer) && cfg_.ple_conv_kernel > 1u) {
			const size_t dil = (cfg_.ple_ngram_size > 0u)
					   ? static_cast<size_t>(cfg_.ple_ngram_size)
					   : 1u;
			const size_t ple_elems = static_cast<size_t>(cfg_.residual_dim()) *
						 static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil;
			bytes += ple_elems * sizeof(float);
		}
		return bytes;
	}

	int export_layer_state(uint32_t layer,
			       uint32_t pos_start,
			       uint32_t n_tokens,
			       cinder_metal_buf_t *shared,
			       size_t byte_offset) override
	{
		if (!shared || experts_only_ || layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t idx = layer - layer_start_;
		const auto &lw = layers_[idx];
		const auto &st = slot_states_[0][idx];
		const size_t need = layer_state_bytes(layer, n_tokens);
		if (byte_offset > info.size || need > info.size - byte_offset)
			return -EINVAL;

		auto *dst = static_cast<uint8_t *>(info.cpu_ptr) + byte_offset;

		size_t cur_off = 0u;
		if (lw.kind == LayerKind::FullAttention) {
			if (pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
				return -EINVAL;
			if (!has_full_attn_ || idx >= paged_kv_layers_.size())
				return -EINVAL;
			const auto &pk = paged_kv_layers_[idx];
			const uint32_t nkvh = cfg_.n_kv_heads;
			const size_t k_bytes = static_cast<size_t>(n_tokens) * nkvh * k_row_bytes_;
			const size_t v_bytes = static_cast<size_t>(n_tokens) * nkvh * v_row_bytes_;
			if (n_tokens > 0u) {
				uint8_t *dst_k = dst + cur_off;
				uint8_t *dst_v = dst + cur_off + k_bytes;
				for (uint32_t t = 0u; t < n_tokens; t++) {
					const uint32_t p = pos_start + t;
					const uint32_t phys = kv_pool_.lookup_block(0u, p >> kKvBlockShift);
					if (phys == kInvalidKvBlock)
						return -EINVAL;
					const uint32_t off_in_blk = p & (kKvBlockSize - 1u);
					for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
						const uint64_t k_src_off = kv_pool_row_offset(
							phys, kvh, off_in_blk, nkvh, k_row_bytes_);
						const uint64_t v_src_off = kv_pool_row_offset(
							phys, kvh, off_in_blk, nkvh, v_row_bytes_);
						std::memcpy(dst_k + (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_,
							    pk.k_pool.data() + k_src_off, k_row_bytes_);
						std::memcpy(dst_v + (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_,
							    pk.v_pool.data() + v_src_off, v_row_bytes_);
					}
				}
				cur_off += k_bytes + v_bytes;
			}
			if (lw.has_qsa && !st.idx_k_raw.empty()) {
				const size_t idx_off = static_cast<size_t>(pos_start) * cfg_.indexer_head_dim;
				const size_t idx_bytes = static_cast<size_t>(n_tokens) *
							 cfg_.indexer_head_dim * sizeof(float);
				if (idx_bytes > 0u) {
					std::memcpy(dst + cur_off,
						    st.idx_k_raw.data() + idx_off, idx_bytes);
					cur_off += idx_bytes;
				}
			}
		} else {
			const size_t conv_bytes = st.conv_state.size() * sizeof(float);
			const size_t s_bytes    = st.delta_s.size() * sizeof(float);
			if (conv_bytes > 0u) {
				std::memcpy(dst + cur_off, st.conv_state.data(), conv_bytes);
				cur_off += conv_bytes;
			}
			if (s_bytes > 0u) {
				std::memcpy(dst + cur_off, st.delta_s.data(), s_bytes);
				cur_off += s_bytes;
			}
		}
		const size_t ple_bytes = st.ple_conv_state.size() * sizeof(float);
		if (ple_bytes > 0u)
			std::memcpy(dst + cur_off, st.ple_conv_state.data(), ple_bytes);
		return 0;
	}

	int import_layer_state(uint32_t layer,
			       uint32_t pos_start,
			       uint32_t n_tokens,
			       cinder_metal_buf_t *shared,
			       size_t byte_offset) override
	{
		if (!shared || experts_only_ || layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (slot_states_.empty() || slot_states_[0].size() != layers_.size())
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t idx = layer - layer_start_;
		const auto &lw = layers_[idx];
		auto &st = slot_states_[0][idx];
		const size_t need = layer_state_bytes(layer, n_tokens);
		if (byte_offset > info.size || need > info.size - byte_offset)
			return -EINVAL;

		const auto *src = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;

		size_t cur_off = 0u;
		if (lw.kind == LayerKind::FullAttention) {
			if (pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
				return -EINVAL;
			if (!has_full_attn_ || idx >= paged_kv_layers_.size())
				return -EINVAL;
			auto &pk = paged_kv_layers_[idx];
			const uint32_t nkvh = cfg_.n_kv_heads;
			const size_t k_bytes = static_cast<size_t>(n_tokens) * nkvh * k_row_bytes_;
			const size_t v_bytes = static_cast<size_t>(n_tokens) * nkvh * v_row_bytes_;
			if (n_tokens > 0u) {
				int erc = kv_pool_.ensure_slot_blocks(0u, pos_start + n_tokens);
				if (erc != 0)
					return erc;
				const uint8_t *src_k = src + cur_off;
				const uint8_t *src_v = src + cur_off + k_bytes;
				for (uint32_t t = 0u; t < n_tokens; t++) {
					const uint32_t p = pos_start + t;
					const uint32_t phys = kv_pool_.lookup_block(0u, p >> kKvBlockShift);
					if (phys == kInvalidKvBlock)
						return -EINVAL;
					const uint32_t off_in_blk = p & (kKvBlockSize - 1u);
					for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
						const uint64_t k_dst_off = kv_pool_row_offset(
							phys, kvh, off_in_blk, nkvh, k_row_bytes_);
						const uint64_t v_dst_off = kv_pool_row_offset(
							phys, kvh, off_in_blk, nkvh, v_row_bytes_);
						std::memcpy(pk.k_pool.data() + k_dst_off,
							    src_k + (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_,
							    k_row_bytes_);
						std::memcpy(pk.v_pool.data() + v_dst_off,
							    src_v + (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_,
							    v_row_bytes_);
					}
				}
				cur_off += k_bytes + v_bytes;
			}
			if (lw.has_qsa && !st.idx_k_raw.empty()) {
				const size_t idx_off = static_cast<size_t>(pos_start) * cfg_.indexer_head_dim;
				const size_t idx_bytes = static_cast<size_t>(n_tokens) *
							 cfg_.indexer_head_dim * sizeof(float);
				if (idx_bytes > 0u) {
					std::memcpy(st.idx_k_raw.data() + idx_off,
						    src + cur_off, idx_bytes);
					cur_off += idx_bytes;
				}
				update_qsa_kpool(lw, st, pos_start, n_tokens);
			}
		} else {
			const size_t conv_bytes = st.conv_state.size() * sizeof(float);
			const size_t s_bytes    = st.delta_s.size() * sizeof(float);
			if (conv_bytes > 0u) {
				std::memcpy(st.conv_state.data(), src + cur_off, conv_bytes);
				cur_off += conv_bytes;
			}
			if (s_bytes > 0u) {
				std::memcpy(st.delta_s.data(), src + cur_off, s_bytes);
				cur_off += s_bytes;
			}
		}
		const size_t ple_bytes = st.ple_conv_state.size() * sizeof(float);
		if (ple_bytes > 0u)
			std::memcpy(st.ple_conv_state.data(), src + cur_off, ple_bytes);
		return 0;
	}

	int capture_state_snapshot(uint32_t seq_len,
				   uint32_t mtp_seq_len,
				   StateSnapshot &out) override
	{
		return capture_state_snapshot_slot(0u, seq_len, mtp_seq_len, out);
	}

	int capture_state_snapshot_slot(uint32_t slot_id,
					uint32_t seq_len,
					uint32_t mtp_seq_len,
					StateSnapshot &out) override
	{
		if (slot_id >= slot_states_.size() || seq_len > max_seq_len_ ||
		    (slot_id == 0u && mtp_seq_len > max_seq_len_))
			return -EINVAL;
		if (!experts_only_ && slot_states_[slot_id].size() != layers_.size())
			return -EINVAL;
		if (!experts_only_ && has_full_attn_ && seq_len > 0u) {
			const uint32_t need_blks = (seq_len + kKvBlockSize - 1u) >> kKvBlockShift;
			if (kv_pool_.slot_num_blocks(slot_id) < need_blks)
				return -EINVAL;
		}
		const uint32_t eff_mtp = (slot_id == 0u && has_mtp_) ? mtp_seq_len : 0u;
		out = StateSnapshot{};
		out.seq_len     = seq_len;
		out.mtp_seq_len = eff_mtp;

		StateSnapshotHeader hdr{kSnapMagicCpu, 2u, layer_start_, layer_end_,
					seq_len, out.mtp_seq_len, has_mtp_ ? 1u : 0u,
					experts_only_ ? 1u : 0u,
					static_cast<uint32_t>(kv_type_k_),
					static_cast<uint32_t>(kv_type_v_)};

		auto append_bytes = [&](const void *p, size_t n) {
			if (n == 0u)
				return;
			size_t cur = out.payload.size();
			out.payload.resize(cur + n);
			std::memcpy(out.payload.data() + cur, p, n);
		};

		append_bytes(&hdr, sizeof(hdr));

		if (!experts_only_) {
			const auto &sstates = slot_states_[slot_id];
			const uint32_t nkvh = cfg_.n_kv_heads;
			const size_t kv_stride_f16 = static_cast<size_t>(nkvh) * cfg_.head_dim;
			for (size_t i = 0; i < layers_.size(); i++) {
				const auto &lw = layers_[i];
				const auto &st = sstates[i];
				if (lw.kind == LayerKind::FullAttention) {
					const auto &pk = paged_kv_layers_[i];
					const size_t k_bytes = static_cast<size_t>(seq_len) * nkvh * k_row_bytes_;
					const size_t v_bytes = static_cast<size_t>(seq_len) * nkvh * v_row_bytes_;
					if (seq_len > 0u) {
						const size_t k_base = out.payload.size();
						out.payload.resize(k_base + k_bytes + v_bytes);
						uint8_t *dst_k = out.payload.data() + k_base;
						uint8_t *dst_v = dst_k + k_bytes;
						for (uint32_t t = 0u; t < seq_len; t++) {
							const uint32_t phys = kv_pool_.lookup_block(
								slot_id, t >> kKvBlockShift);
							const uint32_t off_in_blk = t & (kKvBlockSize - 1u);
							for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
								const uint64_t k_off = kv_pool_row_offset(
									phys, kvh, off_in_blk, nkvh, k_row_bytes_);
								const uint64_t v_off = kv_pool_row_offset(
									phys, kvh, off_in_blk, nkvh, v_row_bytes_);
								std::memcpy(dst_k + (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_,
									    pk.k_pool.data() + k_off, k_row_bytes_);
								std::memcpy(dst_v + (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_,
									    pk.v_pool.data() + v_off, v_row_bytes_);
							}
						}
					}
					if (lw.has_qsa && !st.idx_k_raw.empty()) {
						const size_t idx_bytes = static_cast<size_t>(seq_len) *
									 cfg_.indexer_head_dim * sizeof(float);
						append_bytes(st.idx_k_raw.data(), idx_bytes);
					}
				} else {
					append_bytes(st.conv_state.data(), st.conv_state.size() * sizeof(float));
					append_bytes(st.delta_s.data(), st.delta_s.size() * sizeof(float));
				}
				if (lw.has_ple && !st.ple_conv_state.empty()) {
					append_bytes(st.ple_conv_state.data(),
						     st.ple_conv_state.size() * sizeof(float));
				}
			}

			if (eff_mtp > 0u) {
				const size_t mtp_kv_bytes = static_cast<size_t>(eff_mtp) * kv_stride_f16 * sizeof(uint16_t);
				append_bytes(mtp_state_.k_cache.data(), mtp_kv_bytes);
				append_bytes(mtp_state_.v_cache.data(), mtp_kv_bytes);
			}

			const auto &hist = slot_ple_tok_hist_[slot_id];
			if (cfg_.has_ple() && seq_len > 0u && seq_len <= hist.size()) {
				out.ple_tail_tokens.assign(hist.begin(), hist.begin() + seq_len);
			}
		}
		return 0;
	}

	int restore_state_snapshot(const StateSnapshot &snap,
				   uint32_t restore_seq_len = 0u) override
	{
		return restore_state_snapshot_slot(0u, snap, restore_seq_len, 0u);
	}

	int restore_state_snapshot_slot(uint32_t slot_id,
					const StateSnapshot &snap,
					uint32_t restore_seq_len = 0u,
					uint32_t skip_kv_blocks = 0u) override
	{
		if (slot_id >= slot_states_.size())
			return -EINVAL;
		if (!experts_only_ && slot_states_[slot_id].size() != layers_.size())
			return -EINVAL;

		bool has_owned_recurrent = false;
		for (const auto &lw : layers_) {
			if (lw.kind == LayerKind::LinearAttention || lw.has_ple) {
				has_owned_recurrent = true;
				break;
			}
		}

		StateSnapshotHeader hdr{};
		uint32_t copy_seq = 0u;
		uint32_t mtp_copy = 0u;
		int vrc = validate_state_snapshot_header(
			snap, kSnapMagicCpu, layer_start_, layer_end_, has_mtp_, experts_only_,
			has_owned_recurrent, max_seq_len_, restore_seq_len, hdr, copy_seq, mtp_copy,
			slot_id == 0u, kv_type_k_, kv_type_v_);
		if (vrc != 0)
			return vrc;
		if (experts_only_) {
			if (skip_kv_blocks > 0u)
				return -EINVAL;
			reset_slot(slot_id);
			return 0;
		}

		if (skip_kv_blocks > 0u) {
			if (!has_full_attn_ || skip_kv_blocks > kv_pool_.slot_num_blocks(slot_id))
				return -EINVAL;
			if (static_cast<uint64_t>(skip_kv_blocks) * kKvBlockSize > copy_seq)
				return -EINVAL;
		}

		auto &sstates = slot_states_[slot_id];
		const uint32_t nkvh = cfg_.n_kv_heads;
		const size_t kv_stride_f16 = static_cast<size_t>(nkvh) * cfg_.head_dim;
		const uint32_t start_tok = skip_kv_blocks * kKvBlockSize;

		auto walk_payload = [&](bool do_copy) -> int {
			size_t off = sizeof(hdr);
			auto step = [&](void *dst, size_t copy_bytes, size_t stored_bytes) -> bool {
				if (stored_bytes > snap.payload.size() - off)
					return false;
				if (do_copy && copy_bytes > 0u && dst)
					std::memcpy(dst, snap.payload.data() + off, copy_bytes);
				off += stored_bytes;
				return true;
			};

			for (size_t i = 0; i < layers_.size(); i++) {
				const auto &lw = layers_[i];
				auto &st = sstates[i];
				if (lw.kind == LayerKind::FullAttention) {
					const size_t stored_k = static_cast<size_t>(hdr.seq_len) * nkvh * k_row_bytes_;
					const size_t stored_v = static_cast<size_t>(hdr.seq_len) * nkvh * v_row_bytes_;
					if (stored_k > snap.payload.size() - off)
						return -EINVAL;
					const uint8_t *src_k = snap.payload.data() + off;
					off += stored_k;
					if (stored_v > snap.payload.size() - off)
						return -EINVAL;
					const uint8_t *src_v = snap.payload.data() + off;
					off += stored_v;

					if (do_copy && copy_seq > start_tok) {
						auto &pk = paged_kv_layers_[i];
						for (uint32_t t = start_tok; t < copy_seq; t++) {
							const uint32_t phys = kv_pool_.lookup_block(
								slot_id, t >> kKvBlockShift);
							if (phys == kInvalidKvBlock)
								return -EINVAL;
							const uint32_t off_in_blk = t & (kKvBlockSize - 1u);
							for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
								const uint64_t k_off = kv_pool_row_offset(
									phys, kvh, off_in_blk, nkvh, k_row_bytes_);
								const uint64_t v_off = kv_pool_row_offset(
									phys, kvh, off_in_blk, nkvh, v_row_bytes_);
								std::memcpy(pk.k_pool.data() + k_off,
									    src_k + (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_,
									    k_row_bytes_);
								std::memcpy(pk.v_pool.data() + v_off,
									    src_v + (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_,
									    v_row_bytes_);
							}
						}
					}
					if (lw.has_qsa && !st.idx_k_raw.empty()) {
						const size_t stored_idx = static_cast<size_t>(hdr.seq_len) *
									  cfg_.indexer_head_dim * sizeof(float);
						const size_t copy_idx   = static_cast<size_t>(copy_seq) *
									  cfg_.indexer_head_dim * sizeof(float);
						if (!step(st.idx_k_raw.data(), copy_idx, stored_idx))
							return -EINVAL;
						if (do_copy && copy_seq > 0u)
							update_qsa_kpool(lw, st, 0u, copy_seq);
					}
				} else {
					const size_t conv_b = st.conv_state.size() * sizeof(float);
					const size_t s_b    = st.delta_s.size() * sizeof(float);
					if (!step(st.conv_state.data(), conv_b, conv_b) ||
					    !step(st.delta_s.data(), s_b, s_b))
						return -EINVAL;
				}
				if (lw.has_ple && !st.ple_conv_state.empty()) {
					const size_t ple_b = st.ple_conv_state.size() * sizeof(float);
					if (!step(st.ple_conv_state.data(), ple_b, ple_b))
						return -EINVAL;
				}
			}

			if (has_mtp_ && hdr.mtp_seq_len > 0u) {
				const uint32_t eff_mtp_copy = (slot_id == 0u) ? mtp_copy : 0u;
				const size_t stored_kv = static_cast<size_t>(hdr.mtp_seq_len) * kv_stride_f16 * sizeof(uint16_t);
				const size_t copy_kv   = static_cast<size_t>(eff_mtp_copy) * kv_stride_f16 * sizeof(uint16_t);
				if (!step(slot_id == 0u ? mtp_state_.k_cache.data() : nullptr, copy_kv, stored_kv) ||
				    !step(slot_id == 0u ? mtp_state_.v_cache.data() : nullptr, copy_kv, stored_kv))
					return -EINVAL;
			}
			return 0;
		};

		/* Pre-validate exact required payload byte length before mutating slot state */
		int prc = walk_payload(false);
		if (prc != 0)
			return prc;

		if (skip_kv_blocks == 0u) {
			reset_slot(slot_id);
			if (has_full_attn_ && copy_seq > 0u) {
				int erc = kv_pool_.ensure_slot_blocks(slot_id, copy_seq);
				if (erc != 0)
					return erc;
			}
		} else {
			/* Preserve pinned [0..skip_kv_blocks), allocate trailing blocks atomically before mutating */
			int erc = kv_pool_.ensure_slot_blocks(slot_id, copy_seq);
			if (erc != 0)
				return erc;
			const uint32_t need_blks = (copy_seq + kKvBlockSize - 1u) >> kKvBlockShift;
			if (kv_pool_.slot_num_blocks(slot_id) > need_blks)
				kv_pool_.truncate_slot(slot_id, need_blks);
			reset_slot_non_kv(slot_id);
		}

		prc = walk_payload(true);
		if (prc != 0)
			return prc;

		auto &hist = slot_ple_tok_hist_[slot_id];
		if (cfg_.has_ple() && !snap.ple_tail_tokens.empty()) {
			size_t n = std::min<size_t>(copy_seq, snap.ple_tail_tokens.size());
			if (n <= hist.size())
				std::memcpy(hist.data(), snap.ple_tail_tokens.data(),
					    n * sizeof(int32_t));
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Stage 2b.2 Heterogeneous MoE expert-split primitives               */
	/* ------------------------------------------------------------------ */

	int run_layer_split_moe_begin(uint32_t layer,
				      uint32_t pos,
				      uint32_t n_tokens,
				      uint32_t remote_exp_start,
				      uint32_t remote_exp_end,
				      cinder_metal_buf_t *shared,
				      size_t in_offset,
				      size_t route_offset,
				      bool wire_f32,
				      uint32_t *out_remote_active) override
	{
		return run_layer_split_moe_begin_slot(layer, 0u, pos, n_tokens,
						      remote_exp_start, remote_exp_end,
						      shared, in_offset, route_offset,
						      wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_slot(uint32_t layer,
					   uint32_t slot_id,
					   uint32_t pos,
					   uint32_t n_tokens,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   cinder_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		split_layer_    = 0xFFFFFFFFu;
		split_n_tokens_ = 0u;
		split_local_out_.clear();
		if (experts_only_ || !shared || !out_remote_active || n_tokens == 0u ||
		    slot_id >= slot_states_.size())
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_ ||
		    slot_states_[slot_id].size() != layers_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;

		const size_t idx = layer - layer_start_;
		const auto &lw = layers_[idx];

		const uint32_t d = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_tokens) * res_dim)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int vrc = validate_split_moe_shared(shared, n_tokens, in_offset, route_offset, wire_f32, info);
		if (vrc != 0)
			return vrc;

		if (lw.kind == LayerKind::FullAttention && has_full_attn_) {
			int erc = kv_pool_.ensure_slot_blocks(slot_id, pos + n_tokens);
			if (erc != 0)
				return erc;
		}

		std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);
		std::vector<float> block_out(static_cast<size_t>(n_tokens) * d);
		std::vector<float> attn_inject;

		int rc = run_layer_attn_slot(idx, slot_id, pos, n_tokens, x_norm, block_out, attn_inject);
		if (rc != 0)
			return rc;

		return finish_split_moe_route(layer, lw, block_out, attn_inject, n_tokens,
					      remote_exp_start, remote_exp_end, info,
					      in_offset, route_offset, wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_batched(uint32_t layer,
					      const BatchItem *items,
					      uint32_t n_items,
					      uint32_t remote_exp_start,
					      uint32_t remote_exp_end,
					      cinder_metal_buf_t *shared,
					      size_t in_offset,
					      size_t route_offset,
					      bool wire_f32,
					      uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		if (n_items == 0u)
			return 0;
		split_layer_    = 0xFFFFFFFFu;
		split_n_tokens_ = 0u;
		split_local_out_.clear();
		if (experts_only_ || !shared || !out_remote_active || slot_states_.empty())
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (vrc != 0)
			return vrc;
		for (uint32_t i = 0u; i < n_items; i++) {
			if (slot_states_[items[i].slot_id].size() != layers_.size())
				return -EINVAL;
		}

		const size_t idx = layer - layer_start_;
		const auto &lw = layers_[idx];

		const uint32_t d = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();
		if (hidden_.size() < static_cast<size_t>(n_items) * res_dim)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		vrc = validate_split_moe_shared(shared, n_items, in_offset, route_offset, wire_f32, info);
		if (vrc != 0)
			return vrc;

		if (lw.kind == LayerKind::FullAttention && has_full_attn_) {
			int erc = kv_pool_.ensure_batch_blocks(items, n_items);
			if (erc != 0)
				return erc;
		}

		std::vector<float> x_norm(static_cast<size_t>(n_items) * d);
		std::vector<float> block_out(static_cast<size_t>(n_items) * d);
		std::vector<float> attn_inject;

		int rc = run_layer_attn_batched(idx, items, n_items, x_norm, block_out, attn_inject);
		if (rc != 0)
			return rc;

		return finish_split_moe_route(layer, lw, block_out, attn_inject, n_items,
					      remote_exp_start, remote_exp_end, info,
					      in_offset, route_offset, wire_f32, out_remote_active);
	}

	int run_layer_split_moe_local(uint32_t layer, uint32_t n_tokens) override
	{
		if (experts_only_ || layer != split_layer_ || n_tokens != split_n_tokens_)
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;

		const auto &lw = layers_[layer - layer_start_];
		const uint32_t d = cfg_.d_model;
		split_local_out_.assign(static_cast<size_t>(n_tokens) * d, 0.0f);

		if (lw.is_moe) {
			run_moe_routed_subset(lw, split_x_norm_.data(), n_tokens,
					      split_exp_ids_.data(), split_exp_weights_.data(),
					      exp_start_, exp_end_, split_local_out_.data());

			if (lw.has_shared_expert)
				accumulate_shared_expert(lw, split_x_norm_.data(), n_tokens, split_local_out_.data());
		} else {
			run_swiglu_ffn(lw, split_x_norm_.data(), n_tokens, split_local_out_.data());
		}

		return 0;
	}

	int run_layer_split_moe_finish(uint32_t layer,
				       uint32_t n_tokens,
				       cinder_metal_buf_t *shared,
				       size_t out_offset,
				       bool has_remote,
				       bool wire_f32) override
	{
		if (experts_only_ || layer != split_layer_ || n_tokens != split_n_tokens_)
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;

		const auto &lw = layers_[layer - layer_start_];
		const uint32_t d = cfg_.d_model;
		const size_t n_elems = static_cast<size_t>(n_tokens) * d;
		if (split_local_out_.size() != n_elems ||
		    hidden_.size() < static_cast<size_t>(n_tokens) * cfg_.residual_dim())
			return -EINVAL;

		if (has_remote) {
			if (!shared)
				return -EINVAL;
			struct cinder_metal_buf_info info;
			int rc = cinder_metal_buf_get_info(shared, &info);
			if (rc != 0 || !info.cpu_ptr)
				return rc != 0 ? rc : -EIO;

			const size_t out_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (out_offset > info.size || out_bytes > info.size - out_offset)
				return -EINVAL;
			if (wire_f32 && (out_offset & 3u) != 0u)
				return -EINVAL;
			if (!wire_f32 && (out_offset & 1u) != 0u)
				return -EINVAL;

			std::vector<float> remote_out(n_elems);
			read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + out_offset,
					 remote_out.data(), n_elems, wire_f32);
			for (size_t i = 0; i < n_elems; i++)
				split_local_out_[i] += remote_out[i];
		}

		if (lw.uses_mhc) {
			run_hc_combine(hidden_.data(), split_local_out_.data(),
				       split_ffn_inject_.data(), n_tokens);
		} else {
			for (size_t i = 0; i < n_elems; i++)
				hidden_[i] += split_local_out_[i];
		}
		h_nextn_tokens_ = 0u;
		split_layer_    = 0xFFFFFFFFu;
		split_n_tokens_ = 0u;
		split_local_out_.clear();
		return 0;
	}

	int run_moe_experts_from_shared(uint32_t layer,
					uint32_t n_tokens,
					cinder_metal_buf_t *shared,
					size_t in_offset,
					size_t route_offset,
					size_t out_offset,
					bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;

		const auto &lw = layers_[layer - layer_start_];
		if (!lw.is_moe)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const uint32_t d = cfg_.d_model;
		const uint32_t top_k = cfg_.n_experts_used;
		const size_t n_elems = static_cast<size_t>(n_tokens) * d;
		const size_t io_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t route_entries = static_cast<size_t>(n_tokens) * top_k;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   route_entries * (sizeof(int32_t) + sizeof(float));

		if (in_offset > info.size || io_bytes > info.size - in_offset ||
		    out_offset > info.size || io_bytes > info.size - out_offset ||
		    route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;

		auto *base = static_cast<uint8_t *>(info.cpu_ptr);
		MoeRouteHeader hdr{};
		std::memcpy(&hdr, base + route_offset, sizeof(hdr));
		if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
			return -EINVAL;

		std::vector<int32_t> exp_ids(route_entries);
		std::vector<float> exp_weights(route_entries);
		const uint8_t *rp = base + route_offset + sizeof(hdr);
		std::memcpy(exp_ids.data(), rp, route_entries * sizeof(int32_t));
		rp += route_entries * sizeof(int32_t);
		std::memcpy(exp_weights.data(), rp, route_entries * sizeof(float));

		std::vector<float> x_in(n_elems);
		read_floats_wire(base + in_offset, x_in.data(), n_elems, wire_f32);

		std::vector<float> partial_out(n_elems, 0.0f);
		run_moe_routed_subset(lw, x_in.data(), n_tokens,
				      exp_ids.data(), exp_weights.data(),
				      exp_start_, exp_end_, partial_out.data());

		write_floats_wire(base + out_offset, partial_out.data(), n_elems, wire_f32);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Stage 2b.2 Native MTP (nextn) draft block primitives               */
	/* ------------------------------------------------------------------ */

	int export_mtp_hidden(cinder_metal_buf_t *shared,
			      size_t byte_offset,
			      uint32_t n_tokens,
			      bool wire_f32) override
	{
		if (!shared || experts_only_ || n_tokens == 0u)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t h_dim = cfg_.residual_dim();
		const size_t n_elems = static_cast<size_t>(n_tokens) * h_dim;
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;

		const float *src_ptr = nullptr;
		std::vector<float> fallback_normed;

		if (h_nextn_tokens_ >= n_tokens && h_nextn_.size() >= n_elems) {
			const size_t row_off = static_cast<size_t>(h_nextn_tokens_ - n_tokens) * h_dim;
			src_ptr = h_nextn_.data() + row_off;
		} else if (hidden_.size() >= n_elems && (hidden_.size() % h_dim) == 0u) {
			const size_t hidden_rows = hidden_.size() / h_dim;
			const size_t row_off = (hidden_rows - n_tokens) * h_dim;
			if (cfg_.has_mhc()) {
				src_ptr = hidden_.data() + row_off;
			} else if (output_norm_w_.size() == cfg_.d_model) {
				fallback_normed.resize(n_elems);
				rmsnorm_rows(hidden_.data() + row_off, output_norm_w_.data(),
					     fallback_normed.data(), n_tokens, cfg_.d_model, cfg_.rms_eps);
				src_ptr = fallback_normed.data();
			} else {
				return -EINVAL;
			}
		} else {
			return -EINVAL;
		}

		write_floats_wire(static_cast<uint8_t *>(info.cpu_ptr) + byte_offset,
				  src_ptr, n_elems, wire_f32);
		return 0;
	}

	int run_mtp_step(const int32_t *token_ids,
			 uint32_t pos,
			 uint32_t n_tokens,
			 cinder_metal_buf_t *h_shared,
			 size_t h_offset,
			 bool wire_f32,
			 float *logits_out) override
	{
		if (!has_mtp_ || !has_embed_ || !token_ids || n_tokens == 0u)
			return -EINVAL;
		if (logits_out && (!has_head_ || !lm_head_.data))
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;

		const uint32_t d = cfg_.d_model;
		const uint32_t hc = cfg_.hc_mult;
		const uint32_t res_dim = cfg_.residual_dim();
		const size_t emb_row_bytes = ggml_row_nbytes(token_embd_.type, d);

		/* 1. Embed token_ids into [n_tokens, d] */
		std::vector<float> e_raw(static_cast<size_t>(n_tokens) * d);
		for (uint32_t t = 0; t < n_tokens; t++) {
			const int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
			dequantize_row(token_embd_.type,
				       token_embd_.data + static_cast<size_t>(id) * emb_row_bytes,
				       d, e_raw.data() + static_cast<size_t>(t) * d);
		}

		/* 2. Load h from shared buffer or previous MTP hidden state */
		const size_t h_dim = res_dim;
		std::vector<float> h_in(static_cast<size_t>(n_tokens) * h_dim);
		if (h_shared) {
			struct cinder_metal_buf_info info;
			int rc = cinder_metal_buf_get_info(h_shared, &info);
			if (rc != 0 || !info.cpu_ptr)
				return rc != 0 ? rc : -EIO;
			const size_t h_bytes = h_in.size() * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (h_offset > info.size || h_bytes > info.size - h_offset)
				return -EINVAL;
			read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + h_offset,
					 h_in.data(), h_in.size(), wire_f32);
		} else {
			if (mtp_h_nextn_.size() < h_in.size())
				return -EINVAL;
			const size_t start = mtp_h_nextn_.size() - h_in.size();
			std::memcpy(h_in.data(), mtp_h_nextn_.data() + start, h_in.size() * sizeof(float));
		}

		/* 3. Compute enorm(e), hnorm(h), concat -> eh_proj */
		const uint32_t enorm_dim = static_cast<uint32_t>(mtp_enorm_w_.size());
		const uint32_t hnorm_dim = static_cast<uint32_t>(mtp_hnorm_w_.size());

		std::vector<float> e_norm(static_cast<size_t>(n_tokens) * enorm_dim);
		if (enorm_dim == d) {
			rmsnorm_rows(e_raw.data(), mtp_enorm_w_.data(), e_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		} else {
			/* Per-stream enorm over broadcast embedding */
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t c = 0; c < hc; c++) {
					rmsnorm_vec(e_raw.data() + static_cast<size_t>(t) * d,
						    mtp_enorm_w_.data() + static_cast<size_t>(c) * d,
						    e_norm.data() + (static_cast<size_t>(t) * hc + c) * d,
						    d, cfg_.rms_eps);
				}
			}
		}

		std::vector<float> h_norm(static_cast<size_t>(n_tokens) * hnorm_dim);
		if (hnorm_dim == res_dim && hc > 1u) {
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t c = 0; c < hc; c++) {
					rmsnorm_vec(h_in.data() + (static_cast<size_t>(t) * hc + c) * d,
						    mtp_hnorm_w_.data() + static_cast<size_t>(c) * d,
						    h_norm.data() + (static_cast<size_t>(t) * hc + c) * d,
						    d, cfg_.rms_eps);
				}
			}
		} else if (hnorm_dim == d && h_dim == d) {
			rmsnorm_rows(h_in.data(), mtp_hnorm_w_.data(), h_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		} else {
			/* Collapse hc streams by mean then RMSNorm */
			std::vector<float> h_avg(static_cast<size_t>(n_tokens) * d, 0.0f);
			const float inv_hc = 1.0f / static_cast<float>(hc);
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t c = 0; c < hc; c++) {
					const float *hs = h_in.data() + (static_cast<size_t>(t) * hc + c) * d;
					float *hd = h_avg.data() + static_cast<size_t>(t) * d;
					for (uint32_t i = 0; i < d; i++)
						hd[i] += hs[i] * inv_hc;
				}
			}
			rmsnorm_rows(h_avg.data(), mtp_hnorm_w_.data(), h_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		}

		const uint32_t eh_in_dim  = static_cast<uint32_t>(mtp_eh_proj_.dims[0]);
		const uint32_t eh_out_dim = static_cast<uint32_t>(mtp_eh_proj_.dims[1]);
		const bool per_stream_eh = (cfg_.has_mhc() && mtp_layer_.uses_mhc &&
					    enorm_dim == d &&
					    hnorm_dim == res_dim &&
					    eh_in_dim == 2u * d && eh_out_dim == d);
		const uint32_t mtp_res_dim = mtp_layer_.uses_mhc ? res_dim : d;
		std::vector<float> mtp_hidden(static_cast<size_t>(n_tokens) * mtp_res_dim);

		if (per_stream_eh) {
			/* Real qwen4exp MTP: for each token & hc stream, concat [enorm(e), hnorm(h)_s] -> eh_proj */
			const uint32_t n_rows = n_tokens * hc;
			std::vector<float> eh_in(static_cast<size_t>(n_rows) * eh_in_dim);
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t c = 0; c < hc; c++) {
					float *dst = eh_in.data() + (static_cast<size_t>(t) * hc + c) * eh_in_dim;
					std::memcpy(dst, e_norm.data() + static_cast<size_t>(t) * d,
						    d * sizeof(float));
					std::memcpy(dst + d, h_norm.data() + (static_cast<size_t>(t) * hc + c) * d,
						    d * sizeof(float));
				}
			}
			matmul(eh_in.data(), n_rows, mtp_eh_proj_, nullptr, mtp_hidden.data());
		} else {
			std::vector<float> eh_in(static_cast<size_t>(n_tokens) * eh_in_dim);
			for (uint32_t t = 0; t < n_tokens; t++) {
				float *dst = eh_in.data() + static_cast<size_t>(t) * eh_in_dim;
				if (enorm_dim + hnorm_dim == eh_in_dim) {
					std::memcpy(dst, e_norm.data() + static_cast<size_t>(t) * enorm_dim,
						    enorm_dim * sizeof(float));
					std::memcpy(dst + enorm_dim, h_norm.data() + static_cast<size_t>(t) * hnorm_dim,
						    hnorm_dim * sizeof(float));
				} else if (enorm_dim == d && hnorm_dim == res_dim && eh_in_dim == 2u * res_dim) {
					for (uint32_t c = 0; c < hc; c++) {
						std::memcpy(dst + static_cast<size_t>(c) * d,
							    e_norm.data() + static_cast<size_t>(t) * d,
							    d * sizeof(float));
					}
					std::memcpy(dst + res_dim, h_norm.data() + static_cast<size_t>(t) * res_dim,
						    res_dim * sizeof(float));
				} else {
					return -EINVAL;
				}
			}

			std::vector<float> eh_out(static_cast<size_t>(n_tokens) * eh_out_dim);
			matmul(eh_in.data(), n_tokens, mtp_eh_proj_, nullptr, eh_out.data());

			/* 4. Prepare MTP hidden buffer */
			if (eh_out_dim == mtp_res_dim) {
				mtp_hidden = std::move(eh_out);
			} else if (eh_out_dim == d && mtp_layer_.uses_mhc) {
				for (uint32_t t = 0; t < n_tokens; t++) {
					const float *src = eh_out.data() + static_cast<size_t>(t) * d;
					float *dst = mtp_hidden.data() + static_cast<size_t>(t) * res_dim;
					for (uint32_t c = 0; c < hc; c++)
						std::memcpy(dst + static_cast<size_t>(c) * d, src, d * sizeof(float));
				}
			} else {
				return -EINVAL;
			}
		}

		/* 5. Run 1 FullAttention + FFN/MoE block */
		std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);
		std::vector<float> block_out(static_cast<size_t>(n_tokens) * d);
		std::vector<float> inject;

		if (mtp_layer_.uses_mhc) {
			inject.resize(static_cast<size_t>(n_tokens) * hc);
			run_hc_mix(mtp_hidden.data(), mtp_layer_.hc_attn, n_tokens,
				   x_norm.data(), inject.data());
		} else {
			rmsnorm_rows(mtp_hidden.data(), mtp_layer_.attn_norm_w.data(), x_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		}

		int rc = run_full_attention(mtp_layer_, mtp_state_, x_norm.data(), pos, n_tokens,
					    block_out.data());
		if (rc != 0)
			return rc;

		if (mtp_layer_.uses_mhc) {
			run_hc_combine(mtp_hidden.data(), block_out.data(), inject.data(), n_tokens);
		} else {
			for (size_t i = 0; i < block_out.size(); i++)
				mtp_hidden[i] += block_out[i];
		}

		if (mtp_layer_.uses_mhc) {
			inject.resize(static_cast<size_t>(n_tokens) * hc);
			run_hc_mix(mtp_hidden.data(), mtp_layer_.hc_ffn, n_tokens,
				   x_norm.data(), inject.data());
		} else {
			rmsnorm_rows(mtp_hidden.data(), mtp_layer_.ffn_norm_w.data(), x_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		}

		if (mtp_layer_.is_moe)
			run_moe_ffn(mtp_layer_, x_norm.data(), n_tokens, 0u, cfg_.n_experts, block_out.data());
		else
			run_swiglu_ffn(mtp_layer_, x_norm.data(), n_tokens, block_out.data());

		if (mtp_layer_.uses_mhc) {
			run_hc_combine(mtp_hidden.data(), block_out.data(), inject.data(), n_tokens);
		} else {
			for (size_t i = 0; i < block_out.size(); i++)
				mtp_hidden[i] += block_out[i];
		}

		/* 6. Update MTP h_nextn_ and compute head norm + lm_head */
		std::vector<float> head_in(static_cast<size_t>(n_tokens) * d);
		if (mtp_has_hc_head_) {
			mtp_h_nextn_ = mtp_hidden;
			run_hc_mix(mtp_hidden.data(), mtp_hc_head_, n_tokens, head_in.data(), nullptr);
		} else if (mtp_layer_.uses_mhc && !output_hc_head_.norm_w.empty()) {
			mtp_h_nextn_ = mtp_hidden;
			run_hc_mix(mtp_hidden.data(), output_hc_head_, n_tokens, head_in.data(), nullptr);
		} else {
			const std::vector<float> &hn = !mtp_shared_head_norm_w_.empty()
							       ? mtp_shared_head_norm_w_
							       : output_norm_w_;
			if (hn.size() != d)
				return -EINVAL;
			rmsnorm_rows(mtp_hidden.data(), hn.data(), head_in.data(),
				     n_tokens, d, cfg_.rms_eps);
			if (h_dim == d) {
				mtp_h_nextn_ = head_in;
			} else {
				/* Broadcast d -> hc_dim if trunk expects hc_dim */
				mtp_h_nextn_.resize(static_cast<size_t>(n_tokens) * h_dim);
				for (uint32_t t = 0; t < n_tokens; t++) {
					const float *src = head_in.data() + static_cast<size_t>(t) * d;
					float *dst = mtp_h_nextn_.data() + static_cast<size_t>(t) * h_dim;
					for (uint32_t c = 0; c < hc; c++)
						std::memcpy(dst + static_cast<size_t>(c) * d,
							    src, d * sizeof(float));
				}
			}
		}

		if (logits_out)
			matmul(head_in.data(), n_tokens, lm_head_, nullptr, logits_out);
		return 0;
	}

	int sync() override { return 0; }

private:
	int32_t ple_fill_token() const
	{
		return (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
	}

	void reset_slot_non_kv(uint32_t slot_id)
	{
		if (slot_id >= slot_states_.size())
			return;
		if (!slot_ple_tok_hist_[slot_id].empty()) {
			std::fill(slot_ple_tok_hist_[slot_id].begin(),
				  slot_ple_tok_hist_[slot_id].end(), ple_fill_token());
		}
		for (auto &st : slot_states_[slot_id])
			reset_layer_state(st);
		if (slot_id == 0u)
			reset_mtp_state();
	}

	bool range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const
	{
		if (!has_full_attn_)
			return false;
		for (uint32_t l = layer_start; l < layer_end; l++) {
			if (layers_[l - layer_start_].kind == LayerKind::FullAttention)
				return true;
		}
		return false;
	}

	void reset_mtp_state()
	{
		if (has_mtp_)
			reset_layer_state(mtp_state_);
		h_nextn_.clear();
		h_nextn_tokens_ = 0u;
		mtp_h_nextn_.clear();
	}

	int run_layer_attn_slot(size_t idx,
				uint32_t slot_id,
				uint32_t pos,
				uint32_t n_tokens,
				std::vector<float> &x_norm,
				std::vector<float> &block_out,
				std::vector<float> &attn_inject)
	{
		const auto &lw = layers_[idx];
		auto &st = slot_states_[slot_id][idx];
		const uint32_t d = cfg_.d_model;
		const bool record_history = recurrent_history_enabled_ && (slot_id == 0u);

		if (lw.has_ple) {
			int rc = run_ple(lw, st, slot_ple_tok_hist_[slot_id],
					 hidden_.data(), pos, n_tokens, record_history);
			if (rc != 0)
				return rc;
		}

		if (lw.uses_mhc) {
			attn_inject.resize(static_cast<size_t>(n_tokens) * cfg_.hc_mult);
			run_hc_mix(hidden_.data(), lw.hc_attn, n_tokens,
				   x_norm.data(), attn_inject.data());
		} else {
			rmsnorm_rows(hidden_.data(), lw.attn_norm_w.data(), x_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		}

		if (lw.kind == LayerKind::FullAttention)
			return run_full_attention_paged(idx, slot_id, x_norm.data(), pos, n_tokens, block_out.data());
		return run_linear_attention(lw, st, x_norm.data(), n_tokens,
					    block_out.data(), record_history);
	}

	int run_layer_attn_batched(size_t idx,
				   const BatchItem *items,
				   uint32_t n_items,
				   std::vector<float> &x_norm,
				   std::vector<float> &block_out,
				   std::vector<float> &attn_inject)
	{
		const auto &lw = layers_[idx];
		const uint32_t d = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();

		if (lw.has_ple) {
			for (uint32_t i = 0u; i < n_items; i++) {
				const uint32_t sid = items[i].slot_id;
				int rc = run_ple(lw, slot_states_[sid][idx],
						 slot_ple_tok_hist_[sid],
						 hidden_.data() + static_cast<size_t>(i) * res_dim,
						 items[i].pos, 1u, false);
				if (rc != 0)
					return rc;
			}
		}

		if (lw.uses_mhc) {
			attn_inject.resize(static_cast<size_t>(n_items) * cfg_.hc_mult);
			run_hc_mix(hidden_.data(), lw.hc_attn, n_items,
				   x_norm.data(), attn_inject.data());
		} else {
			rmsnorm_rows(hidden_.data(), lw.attn_norm_w.data(), x_norm.data(),
				     n_items, d, cfg_.rms_eps);
		}

		for (uint32_t i = 0u; i < n_items; i++) {
			const uint32_t sid = items[i].slot_id;
			auto &st = slot_states_[sid][idx];
			const float *xi = x_norm.data() + static_cast<size_t>(i) * d;
			float *oi = block_out.data() + static_cast<size_t>(i) * d;
			int rc = (lw.kind == LayerKind::FullAttention)
				? run_full_attention_paged(idx, sid, xi, items[i].pos, 1u, oi)
				: run_linear_attention(lw, st, xi, 1u, oi, false);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	void run_layer_post_attn_and_ffn(const CpuLayerWeights &lw,
					 uint32_t n_tokens,
					 std::vector<float> &x_norm,
					 std::vector<float> &block_out,
					 std::vector<float> &inject)
	{
		const uint32_t d = cfg_.d_model;
		if (lw.uses_mhc) {
			run_hc_combine(hidden_.data(), block_out.data(), inject.data(), n_tokens);
		} else {
			for (size_t i = 0; i < block_out.size(); i++)
				hidden_[i] += block_out[i];
		}

		if (lw.uses_mhc) {
			inject.resize(static_cast<size_t>(n_tokens) * cfg_.hc_mult);
			run_hc_mix(hidden_.data(), lw.hc_ffn, n_tokens,
				   x_norm.data(), inject.data());
		} else {
			rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), x_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
		}

		if (lw.is_moe)
			run_moe_ffn(lw, x_norm.data(), n_tokens, exp_start_, exp_end_, block_out.data());
		else
			run_swiglu_ffn(lw, x_norm.data(), n_tokens, block_out.data());

		if (lw.uses_mhc) {
			run_hc_combine(hidden_.data(), block_out.data(), inject.data(), n_tokens);
		} else {
			for (size_t i = 0; i < block_out.size(); i++)
				hidden_[i] += block_out[i];
		}
	}

	int validate_split_moe_shared(cinder_metal_buf_t *shared,
				      uint32_t n_tokens,
				      size_t in_offset,
				      size_t route_offset,
				      bool wire_f32,
				      struct cinder_metal_buf_info &info) const
	{
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t in_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t in_bytes = in_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t route_entries = static_cast<size_t>(n_tokens) * cfg_.n_experts_used;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   route_entries * (sizeof(int32_t) + sizeof(float));
		if (in_offset > info.size || in_bytes > info.size - in_offset ||
		    route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if (wire_f32 && (in_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (in_offset & 1u) != 0u)
			return -EINVAL;
		return 0;
	}

	int finish_split_moe_route(uint32_t layer,
				   const CpuLayerWeights &lw,
				   const std::vector<float> &block_out,
				   const std::vector<float> &attn_inject,
				   uint32_t n_tokens,
				   uint32_t remote_exp_start,
				   uint32_t remote_exp_end,
				   const struct cinder_metal_buf_info &info,
				   size_t in_offset,
				   size_t route_offset,
				   bool wire_f32,
				   uint32_t *out_remote_active)
	{
		const uint32_t d = cfg_.d_model;

		if (lw.uses_mhc) {
			run_hc_combine(hidden_.data(), block_out.data(), attn_inject.data(), n_tokens);
		} else {
			for (size_t i = 0; i < block_out.size(); i++)
				hidden_[i] += block_out[i];
		}
		h_nextn_tokens_ = 0u;

		/* Pre-FFN norm / mHC mix saved for local + remote experts */
		split_x_norm_.resize(static_cast<size_t>(n_tokens) * d);
		if (lw.uses_mhc) {
			split_ffn_inject_.resize(static_cast<size_t>(n_tokens) * cfg_.hc_mult);
			run_hc_mix(hidden_.data(), lw.hc_ffn, n_tokens,
				   split_x_norm_.data(), split_ffn_inject_.data());
		} else {
			split_ffn_inject_.clear();
			rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), split_x_norm_.data(),
				     n_tokens, d, cfg_.rms_eps);
		}

		if (!lw.is_moe) {
			*out_remote_active = 0u;
			split_layer_       = layer;
			split_n_tokens_    = n_tokens;
			return 0;
		}

		/* Router top-K */
		const uint32_t top_k = cfg_.n_experts_used;
		run_moe_router(lw, split_x_norm_.data(), n_tokens, split_exp_ids_, split_exp_weights_);

		uint32_t remote_active = 0u;
		for (int32_t eid : split_exp_ids_) {
			if (eid >= 0 &&
			    static_cast<uint32_t>(eid) >= remote_exp_start &&
			    static_cast<uint32_t>(eid) < remote_exp_end) {
				remote_active++;
			}
		}

		if (remote_active > 0u) {
			const size_t in_elems = static_cast<size_t>(n_tokens) * d;
			const size_t route_entries = static_cast<size_t>(n_tokens) * top_k;
			auto *base = static_cast<uint8_t *>(info.cpu_ptr);
			write_floats_wire(base + in_offset, split_x_norm_.data(), in_elems, wire_f32);

			MoeRouteHeader hdr{};
			hdr.n_tokens        = n_tokens;
			hdr.top_k           = top_k;
			hdr.n_active_remote = remote_active;
			hdr.reserved        = 0u;

			uint8_t *rp = base + route_offset;
			std::memcpy(rp, &hdr, sizeof(hdr));
			rp += sizeof(hdr);
			std::memcpy(rp, split_exp_ids_.data(), route_entries * sizeof(int32_t));
			rp += route_entries * sizeof(int32_t);
			std::memcpy(rp, split_exp_weights_.data(), route_entries * sizeof(float));
		}

		*out_remote_active = remote_active;
		split_layer_       = layer;
		split_n_tokens_    = n_tokens;
		return 0;
	}

	void clear_weights()
	{
		token_embd_ = TensorView{};
		lm_head_    = TensorView{};
		ple_embd_   = TensorView{};
		output_norm_w_.clear();
		output_hc_head_ = CpuHcBlock{};
		layers_.clear();
		paged_kv_layers_.clear();
		kv_pool_       = KvBlockPool{};
		has_full_attn_ = false;
		kv_type_k_     = KvCacheType::F16;
		kv_type_v_     = KvCacheType::F16;
		k_row_bytes_   = 0u;
		v_row_bytes_   = 0u;
		slot_states_.clear();
		slot_ple_tok_hist_.clear();
		owned_blobs_.clear();
		materialized_views_.clear();
		resolved_cache_.clear();
		max_seq_len_  = 0u;
		layer_start_  = 0u;
		layer_end_    = 0u;
		experts_only_ = false;
		exp_start_    = 0u;
		exp_end_      = 0u;
		has_embed_    = false;
		has_head_     = false;
		has_ple_embd_ = false;
		ple_scale_    = 1.0f;
		split_layer_    = 0xFFFFFFFFu;
		split_n_tokens_ = 0u;
		has_mtp_      = false;
		mtp_has_hc_head_ = false;
		mtp_enorm_w_.clear();
		mtp_hnorm_w_.clear();
		mtp_shared_head_norm_w_.clear();
		mtp_hc_head_ = CpuHcBlock{};
		mtp_layer_   = CpuLayerWeights{};
		mtp_state_   = CpuLayerState{};
		mtp_h_nextn_.clear();
		h_nextn_.clear();
		h_nextn_tokens_ = 0u;
		recurrent_history_enabled_ = false;
		recurrent_history_slots_   = 0u;
	}

	static void write_floats_wire(uint8_t *dst, const float *src, size_t n_elems, bool wire_f32)
	{
		if (wire_f32) {
			std::memcpy(dst, src, n_elems * sizeof(float));
		} else {
			for (size_t i = 0; i < n_elems; i++)
				write_u16_le(dst + i * 2u, f32_to_f16(src[i]));
		}
	}

	static void read_floats_wire(const uint8_t *src, float *dst, size_t n_elems, bool wire_f32)
	{
		if (wire_f32) {
			std::memcpy(dst, src, n_elems * sizeof(float));
		} else {
			for (size_t i = 0; i < n_elems; i++)
				dst[i] = f16_to_f32(read_u16_le(src + i * 2u));
		}
	}

	static void rmsnorm_vec(const float *x, const float *w, float *out, uint32_t n, float eps)
	{
		float ss = 0.0f;
		for (uint32_t i = 0; i < n; i++)
			ss += x[i] * x[i];
		const float inv = 1.0f / std::sqrtf(ss / static_cast<float>(n) + eps);
		for (uint32_t i = 0; i < n; i++)
			out[i] = x[i] * inv * w[i];
	}

	static void rmsnorm_rows(const float *x,
				 const float *w,
				 float *out,
				 uint32_t n_tokens,
				 uint32_t d,
				 float eps)
	{
		for (uint32_t t = 0; t < n_tokens; t++) {
			rmsnorm_vec(x + static_cast<size_t>(t) * d, w,
				    out + static_cast<size_t>(t) * d, d, eps);
		}
	}

	void matmul(const float *x,
		    uint32_t n_tokens,
		    const TensorView &w,
		    const std::vector<float> *bias,
		    float *y) const
	{
		const uint64_t K = w.dims[0];
		const uint32_t R = static_cast<uint32_t>(w.dims[1]);
		const size_t row_bytes = ggml_row_nbytes(w.type, K);
		const float *bias_ptr = (bias && bias->size() == R) ? bias->data() : nullptr;

		pool_->parallel_rows(R, [&](uint32_t r0, uint32_t r1) {
			for (uint32_t r = r0; r < r1; r++) {
				const uint8_t *row_ptr = w.data + static_cast<size_t>(r) * row_bytes;
				const float b = bias_ptr ? bias_ptr[r] : 0.0f;
				for (uint32_t t = 0; t < n_tokens; t++) {
					const float *xt = x + static_cast<size_t>(t) * K;
					y[static_cast<size_t>(t) * R + r] =
						dot_quant_row(w.type, row_ptr, xt, K) + b;
				}
			}
		});
	}

	static void apply_rope_vec(float *vec,
				   uint32_t rdim,
				   uint32_t pos,
				   float theta,
				   bool neox)
	{
		const uint32_t half = rdim / 2u;
		const float fpos = static_cast<float>(pos);
		const float inv_rdim = 1.0f / static_cast<float>(rdim);

		if (neox) {
			for (uint32_t i = 0; i < half; i++) {
				const float freq = 1.0f / std::powf(theta, 2.0f * static_cast<float>(i) * inv_rdim);
				const float ang  = fpos * freq;
				const float c    = std::cosf(ang);
				const float s    = std::sinf(ang);
				const float x0   = vec[i];
				const float x1   = vec[i + half];
				vec[i]        = x0 * c - x1 * s;
				vec[i + half] = x0 * s + x1 * c;
			}
		} else {
			for (uint32_t i = 0; i < half; i++) {
				const float freq = 1.0f / std::powf(theta, 2.0f * static_cast<float>(i) * inv_rdim);
				const float ang  = fpos * freq;
				const float c    = std::cosf(ang);
				const float s    = std::sinf(ang);
				const float x0   = vec[2u * i];
				const float x1   = vec[2u * i + 1u];
				vec[2u * i]      = x0 * c - x1 * s;
				vec[2u * i + 1u] = x0 * s + x1 * c;
			}
		}
	}

	const TensorView *resolve_tensor(const ModelStore &store, const std::string &name) const
	{
		auto it = resolved_cache_.find(name);
		if (it != resolved_cache_.end())
			return it->second;
		const TensorView *tv = store.find_tensor(name);
		if (!tv)
			return nullptr;
		std::vector<uint8_t> scratch;
		const uint8_t *ptr = nullptr;
		size_t nbytes = 0u;
		if (store.materialize_tensor(*tv, scratch, &ptr, &nbytes, nullptr) != 0)
			return nullptr;
		if (ptr == tv->data && nbytes == tv->nbytes) {
			resolved_cache_[name] = tv;
			return tv;
		}
		owned_blobs_.push_back(std::move(scratch));
		TensorView mv = *tv;
		mv.data   = owned_blobs_.back().data();
		mv.nbytes = nbytes;
		materialized_views_.push_back(std::move(mv));
		const TensorView *res = &materialized_views_.back();
		resolved_cache_[name] = res;
		return res;
	}

	void apply_rope(float *vec, uint32_t pos) const
	{
		const uint32_t rdim = cfg_.rotary_dim > 0u ? cfg_.rotary_dim : cfg_.head_dim;
		apply_rope_vec(vec, rdim, pos, cfg_.rope_theta, cfg_.rope_neox);
	}

	int load_hc_block(const ModelStore &store,
			  const std::string &prefix,
			  bool want_inject,
			  CpuHcBlock &out) const
	{
		const uint64_t hc_dim = cfg_.residual_dim();
		const uint64_t rank   = cfg_.hc_low_rank;
		const uint64_t hc     = cfg_.hc_mult;
		if (hc <= 1u || rank == 0u)
			return -EINVAL;

		const TensorView *wn = resolve_tensor(store, prefix + "norm.weight");
		if (!wn)
			return -ENOENT;
		const TensorView *wu = resolve_tensor(store, prefix + "up.weight");
		if (!wu)
			return -ENOENT;

		CpuHcBlock tmp{};
		if (load_tensor_f32(wn, tmp.norm_w) != 0 || tmp.norm_w.size() != hc_dim)
			return -EINVAL;
		if (validate_matrix_tensor(wu, rank, hc_dim) != 0)
			return -EINVAL;
		tmp.up = *wu;

		if (want_inject) {
			const TensorView *wdi = resolve_tensor(store, prefix + "down_inject.weight");
			if (wdi) {
				if (validate_matrix_tensor(wdi, hc_dim, rank + hc) != 0)
					return -EINVAL;
				tmp.down       = slice_matrix_rows(*wdi, 0u, rank);
				tmp.inject     = slice_matrix_rows(*wdi, rank, hc);
				tmp.has_inject = true;
			} else {
				const TensorView *wd = resolve_tensor(store, prefix + "down.weight");
				const TensorView *wi = resolve_tensor(store, prefix + "inject.weight");
				if (!wd || !wi)
					return -ENOENT;
				if (validate_matrix_tensor(wd, hc_dim, rank) != 0 ||
				    validate_matrix_tensor(wi, hc_dim, hc) != 0)
					return -EINVAL;
				tmp.down       = *wd;
				tmp.inject     = *wi;
				tmp.has_inject = true;
			}
		} else {
			const TensorView *wd = resolve_tensor(store, prefix + "down.weight");
			if (!wd)
				return -ENOENT;
			if (validate_matrix_tensor(wd, hc_dim, rank) != 0)
				return -EINVAL;
			tmp.down       = *wd;
			tmp.has_inject = false;
		}

		out = std::move(tmp);
		return 0;
	}

	int load_moe_weights(const ModelStore &store,
			     const std::string &pfx,
			     CpuLayerWeights &lw,
			     bool experts_only) const
	{
		if (cfg_.n_experts == 0u || cfg_.n_experts_used == 0u)
			return -EINVAL;

		const TensorView *gup = resolve_tensor(store, pfx + "ffn_gate_up_exps.weight");
		const TensorView *ge  = resolve_tensor(store, pfx + "ffn_gate_exps.weight");
		const TensorView *ue  = resolve_tensor(store, pfx + "ffn_up_exps.weight");
		const TensorView *de  = resolve_tensor(store, pfx + "ffn_down_exps.weight");
		if (!de)
			return -ENOENT;

		uint32_t d_ff_exp = cfg_.d_ff_expert;
		if (d_ff_exp == 0u)
			d_ff_exp = static_cast<uint32_t>(de->dims[0]);
		if (d_ff_exp == 0u)
			return -EINVAL;

		if (validate_expert_tensor(de, d_ff_exp, cfg_.d_model, cfg_.n_experts) != 0)
			return -EINVAL;

		if (gup) {
			if (validate_expert_tensor(gup, cfg_.d_model, 2u * static_cast<uint64_t>(d_ff_exp),
						   cfg_.n_experts) != 0)
				return -EINVAL;
			lw.ffn_gate_up_exps   = *gup;
			lw.fused_gate_up_exps = true;
		} else {
			if (!ge || !ue)
				return -ENOENT;
			if (validate_expert_tensor(ge, cfg_.d_model, d_ff_exp, cfg_.n_experts) != 0 ||
			    validate_expert_tensor(ue, cfg_.d_model, d_ff_exp, cfg_.n_experts) != 0)
				return -EINVAL;
			lw.ffn_gate_exps      = *ge;
			lw.ffn_up_exps        = *ue;
			lw.fused_gate_up_exps = false;
		}
		lw.ffn_down_exps = *de;
		lw.d_ff_expert   = d_ff_exp;
		lw.is_moe        = true;

		if (experts_only)
			return 0;

		const TensorView *router = resolve_tensor(store, pfx + "ffn_gate_inp.weight");
		if (!router)
			return -ENOENT;
		if (validate_matrix_tensor(router, cfg_.d_model, cfg_.n_experts) != 0)
			return -EINVAL;
		lw.ffn_gate_inp = *router;

		const TensorView *sg = resolve_tensor(store, pfx + "ffn_gate_shexp.weight");
		const TensorView *su = resolve_tensor(store, pfx + "ffn_up_shexp.weight");
		const TensorView *sd = resolve_tensor(store, pfx + "ffn_down_shexp.weight");
		const TensorView *si = resolve_tensor(store, pfx + "ffn_gate_inp_shexp.weight");
		if (sg || su || sd || cfg_.has_shared_expert) {
			if (!sg || !su || !sd)
				return -ENOENT;
			uint32_t d_ff_sh = cfg_.d_ff_shared;
			if (d_ff_sh == 0u)
				d_ff_sh = static_cast<uint32_t>(sg->dims[1]);
			if (validate_matrix_tensor(sg, cfg_.d_model, d_ff_sh) != 0 ||
			    validate_matrix_tensor(su, cfg_.d_model, d_ff_sh) != 0 ||
			    validate_matrix_tensor(sd, d_ff_sh, cfg_.d_model) != 0)
				return -EINVAL;
			lw.ffn_gate_shexp = *sg;
			lw.ffn_up_shexp   = *su;
			lw.ffn_down_shexp = *sd;
			lw.d_ff_shared    = d_ff_sh;
			if (si) {
				if (load_tensor_f32(si, lw.ffn_gate_inp_shexp) != 0 ||
				    lw.ffn_gate_inp_shexp.size() != cfg_.d_model)
					return -EINVAL;
			} else {
				lw.ffn_gate_inp_shexp.clear();
			}
			lw.has_shared_expert = true;
		}
		return 0;
	}

	int load_layer(const ModelStore &store, uint32_t l, CpuLayerWeights &lw, bool is_mtp) const
	{
		const std::string pfx = "blk." + std::to_string(l) + ".";

		if (experts_only_)
			return load_moe_weights(store, pfx, lw, true);

		lw.kind = is_mtp ? LayerKind::FullAttention : cfg_.layer_kind(l);

		/* mHC vs standard RMSNorm */
		if (is_mtp) {
			lw.uses_mhc = (cfg_.has_mhc() &&
				       resolve_tensor(store, pfx + "hc_attn_norm.weight") != nullptr);
		} else {
			lw.uses_mhc = cfg_.has_mhc();
		}

		if (lw.uses_mhc) {
			int rc = load_hc_block(store, pfx + "hc_attn_", true, lw.hc_attn);
			if (rc != 0)
				return rc;
			rc = load_hc_block(store, pfx + "hc_ffn_", true, lw.hc_ffn);
			if (rc != 0)
				return rc;
		} else {
			const TensorView *anorm = resolve_tensor(store, pfx + "attn_norm.weight");
			if (!anorm)
				return -ENOENT;
			int rc = load_tensor_f32(anorm, lw.attn_norm_w);
			if (rc != 0 || lw.attn_norm_w.size() != cfg_.d_model)
				return -EINVAL;

			const TensorView *fnorm = resolve_tensor(store, pfx + "ffn_norm.weight");
			if (!fnorm)
				fnorm = resolve_tensor(store, pfx + "post_attention_norm.weight");
			if (!fnorm)
				return -ENOENT;
			rc = load_tensor_f32(fnorm, lw.ffn_norm_w);
			if (rc != 0 || lw.ffn_norm_w.size() != cfg_.d_model)
				return -EINVAL;
		}

		/* PLE weights on PLE layers */
		if (!is_mtp && cfg_.is_ple_layer(l)) {
			const uint64_t hc_dim = cfg_.residual_dim();
			const uint64_t ple_in = static_cast<uint64_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
			if (ple_in == 0u || cfg_.ple_conv_kernel == 0u || cfg_.ple_ngram_size == 0u)
				return -EINVAL;

			const TensorView *pk  = resolve_tensor(store, pfx + "ple_key.weight");
			const TensorView *pv  = resolve_tensor(store, pfx + "ple_value.weight");
			const TensorView *pnk = resolve_tensor(store, pfx + "ple_norm_key.weight");
			const TensorView *pnq = resolve_tensor(store, pfx + "ple_norm_query.weight");
			const TensorView *pnc = resolve_tensor(store, pfx + "ple_norm_conv.weight");
			const TensorView *pcv = resolve_tensor(store, pfx + "ple_conv1d.weight");
			if (!pk || !pv || !pnk || !pnq || !pnc || !pcv)
				return -ENOENT;

			if (validate_matrix_tensor(pk, ple_in, hc_dim) != 0 ||
			    validate_matrix_tensor(pv, ple_in, cfg_.d_model) != 0)
				return -EINVAL;
			lw.ple_key   = *pk;
			lw.ple_value = *pv;

			if (load_tensor_f32(pnk, lw.ple_norm_key) != 0 || lw.ple_norm_key.size() != hc_dim ||
			    load_tensor_f32(pnq, lw.ple_norm_query) != 0 || lw.ple_norm_query.size() != hc_dim ||
			    load_tensor_f32(pnc, lw.ple_norm_conv) != 0 || lw.ple_norm_conv.size() != hc_dim)
				return -EINVAL;

			if (load_conv1d_weight_f32(pcv, cfg_.ple_conv_kernel,
						   static_cast<uint32_t>(hc_dim),
						   lw.ple_conv1d_w) != 0)
				return -EINVAL;

			lw.has_ple = true;
			lw.ple_idx = 0u;
			for (size_t i = 0; i < cfg_.ple_layers.size(); i++) {
				if (cfg_.ple_layers[i] == l) {
					lw.ple_idx = static_cast<uint32_t>(i);
					break;
				}
			}
		}

		/* Attention / Gated DeltaNet weights */
		if (lw.kind == LayerKind::FullAttention) {
			if (cfg_.n_heads == 0u || cfg_.n_kv_heads == 0u || cfg_.head_dim == 0u)
				return -EINVAL;
			const uint64_t q_dim  = static_cast<uint64_t>(cfg_.n_heads) * cfg_.head_dim;
			const uint64_t kv_dim = static_cast<uint64_t>(cfg_.n_kv_heads) * cfg_.head_dim;

			const TensorView *wq = resolve_tensor(store, pfx + "attn_q.weight");
			const TensorView *wk = resolve_tensor(store, pfx + "attn_k.weight");
			const TensorView *wv = resolve_tensor(store, pfx + "attn_v.weight");
			const TensorView *wo = resolve_tensor(store, pfx + "attn_output.weight");
			if (!wq || !wk || !wv || !wo)
				return -ENOENT;

			lw.has_output_gate = (wq->dims[1] == 2u * q_dim);
			const uint64_t expected_q_out = lw.has_output_gate ? (2u * q_dim) : q_dim;
			if (validate_matrix_tensor(wq, cfg_.d_model, expected_q_out) != 0 ||
			    validate_matrix_tensor(wk, cfg_.d_model, kv_dim) != 0 ||
			    validate_matrix_tensor(wv, cfg_.d_model, kv_dim) != 0 ||
			    validate_matrix_tensor(wo, q_dim, cfg_.d_model) != 0)
				return -EINVAL;

			lw.attn_q      = *wq;
			lw.attn_k      = *wk;
			lw.attn_v      = *wv;
			lw.attn_output = *wo;

			if (const TensorView *bq = resolve_tensor(store, pfx + "attn_q.bias")) {
				if (load_tensor_f32(bq, lw.attn_q_bias) != 0 ||
				    lw.attn_q_bias.size() != static_cast<size_t>(expected_q_out))
					return -EINVAL;
			}
			if (const TensorView *bk = resolve_tensor(store, pfx + "attn_k.bias")) {
				if (load_tensor_f32(bk, lw.attn_k_bias) != 0 ||
				    lw.attn_k_bias.size() != static_cast<size_t>(kv_dim))
					return -EINVAL;
			}
			if (const TensorView *bv = resolve_tensor(store, pfx + "attn_v.bias")) {
				if (load_tensor_f32(bv, lw.attn_v_bias) != 0 ||
				    lw.attn_v_bias.size() != static_cast<size_t>(kv_dim))
					return -EINVAL;
			}
			if (const TensorView *bo = resolve_tensor(store, pfx + "attn_output.bias")) {
				if (load_tensor_f32(bo, lw.attn_output_bias) != 0 ||
				    lw.attn_output_bias.size() != cfg_.d_model)
					return -EINVAL;
			}
			if (const TensorView *qn = resolve_tensor(store, pfx + "attn_q_norm.weight")) {
				if (load_tensor_f32(qn, lw.attn_q_norm_w) != 0 ||
				    lw.attn_q_norm_w.size() != cfg_.head_dim)
					return -EINVAL;
			}
			if (const TensorView *kn = resolve_tensor(store, pfx + "attn_k_norm.weight")) {
				if (load_tensor_f32(kn, lw.attn_k_norm_w) != 0 ||
				    lw.attn_k_norm_w.size() != cfg_.head_dim)
					return -EINVAL;
			}

			/* Optional QSA indexer weights on full-attn layers with compress_ratios[l] > 0 */
			const uint32_t kpool = is_mtp ? 0u : cfg_.qsa_compress_ratio(l);
			if (kpool > 0u) {
				const TensorView *iq = resolve_tensor(store, pfx + "indexer.q_proj.weight");
				const TensorView *ik = resolve_tensor(store, pfx + "indexer.k_proj.weight");
				const TensorView *iqn = resolve_tensor(store, pfx + "indexer.q_norm.weight");
				const TensorView *ikn = resolve_tensor(store, pfx + "indexer.k_norm.weight");
				if (iq || ik || iqn || ikn) {
					if (!iq || !ik || !iqn || !ikn)
						return -ENOENT;
					if (cfg_.indexer_n_heads == 0u || cfg_.indexer_head_dim == 0u)
						return -EINVAL;
					const uint64_t idx_q_out = static_cast<uint64_t>(cfg_.indexer_n_heads) *
								   cfg_.indexer_head_dim;
					if (validate_matrix_tensor(iq, cfg_.d_model, idx_q_out) != 0 ||
					    validate_matrix_tensor(ik, cfg_.d_model, cfg_.indexer_head_dim) != 0)
						return -EINVAL;
					if (load_tensor_f32(iqn, lw.indexer_q_norm) != 0 ||
					    lw.indexer_q_norm.size() != cfg_.indexer_head_dim ||
					    load_tensor_f32(ikn, lw.indexer_k_norm) != 0 ||
					    lw.indexer_k_norm.size() != cfg_.indexer_head_dim)
						return -EINVAL;
					lw.indexer_q_proj = *iq;
					lw.indexer_k_proj = *ik;
					lw.has_qsa        = true;
					lw.qsa_kpool      = kpool;
				}
			}
		} else {
			if (cfg_.ssm_key_heads == 0u || cfg_.ssm_val_heads == 0u ||
			    cfg_.ssm_key_dim == 0u || cfg_.ssm_val_dim == 0u ||
			    cfg_.ssm_conv_kernel == 0u)
				return -EINVAL;
			const uint64_t expect_qkv = 2u * static_cast<uint64_t>(cfg_.ssm_key_heads) * cfg_.ssm_key_dim +
						    static_cast<uint64_t>(cfg_.ssm_val_heads) * cfg_.ssm_val_dim;
			const uint64_t expect_inner = static_cast<uint64_t>(cfg_.ssm_val_heads) * cfg_.ssm_val_dim;
			if (cfg_.ssm_qkv_dim != expect_qkv || cfg_.ssm_inner_dim != expect_inner)
				return -EINVAL;

			/* Support fused attn_qkvz.weight or separate attn_qkv + attn_gate */
			const TensorView *qkvz = resolve_tensor(store, pfx + "attn_qkvz.weight");
			if (qkvz) {
				if (validate_matrix_tensor(qkvz, cfg_.d_model,
							   static_cast<uint64_t>(cfg_.ssm_qkv_dim) +
								   cfg_.ssm_inner_dim) != 0)
					return -EINVAL;
				lw.attn_qkv  = slice_matrix_rows(*qkvz, 0u, cfg_.ssm_qkv_dim);
				lw.attn_gate = slice_matrix_rows(*qkvz, cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim);
			} else {
				const TensorView *qkv  = resolve_tensor(store, pfx + "attn_qkv.weight");
				const TensorView *gate = resolve_tensor(store, pfx + "attn_gate.weight");
				if (!qkv || !gate)
					return -ENOENT;
				if (validate_matrix_tensor(qkv, cfg_.d_model, cfg_.ssm_qkv_dim) != 0 ||
				    validate_matrix_tensor(gate, cfg_.d_model, cfg_.ssm_inner_dim) != 0)
					return -EINVAL;
				lw.attn_qkv  = *qkv;
				lw.attn_gate = *gate;
			}

			/* Support fused ssm_ba.weight or separate ssm_alpha + ssm_beta */
			const TensorView *ba = resolve_tensor(store, pfx + "ssm_ba.weight");
			if (ba) {
				if (validate_matrix_tensor(ba, cfg_.d_model,
							   2u * static_cast<uint64_t>(cfg_.ssm_val_heads)) != 0)
					return -EINVAL;
				lw.ssm_beta  = slice_matrix_rows(*ba, 0u, cfg_.ssm_val_heads);
				lw.ssm_alpha = slice_matrix_rows(*ba, cfg_.ssm_val_heads, cfg_.ssm_val_heads);
			} else {
				const TensorView *alpha = resolve_tensor(store, pfx + "ssm_alpha.weight");
				const TensorView *beta  = resolve_tensor(store, pfx + "ssm_beta.weight");
				if (!alpha || !beta)
					return -ENOENT;
				if (validate_matrix_tensor(alpha, cfg_.d_model, cfg_.ssm_val_heads) != 0 ||
				    validate_matrix_tensor(beta, cfg_.d_model, cfg_.ssm_val_heads) != 0)
					return -EINVAL;
				lw.ssm_alpha = *alpha;
				lw.ssm_beta  = *beta;
			}

			const TensorView *dt_b  = resolve_tensor(store, pfx + "ssm_dt.bias");
			const TensorView *ssm_a = resolve_tensor(store, pfx + "ssm_a");
			const TensorView *conv  = resolve_tensor(store, pfx + "ssm_conv1d.weight");
			const TensorView *snorm = resolve_tensor(store, pfx + "ssm_norm.weight");
			const TensorView *sout  = resolve_tensor(store, pfx + "ssm_out.weight");

			if (!dt_b || !ssm_a || !conv || !snorm || !sout)
				return -ENOENT;
			if (validate_matrix_tensor(sout, cfg_.ssm_inner_dim, cfg_.d_model) != 0)
				return -EINVAL;
			lw.ssm_out = *sout;

			if (load_tensor_f32(dt_b, lw.ssm_dt_bias) != 0 ||
			    lw.ssm_dt_bias.size() != cfg_.ssm_val_heads)
				return -EINVAL;
			if (load_tensor_f32(ssm_a, lw.ssm_a) != 0 ||
			    lw.ssm_a.size() != cfg_.ssm_val_heads)
				return -EINVAL;
			if (load_tensor_f32(snorm, lw.ssm_norm_w) != 0 ||
			    lw.ssm_norm_w.size() != cfg_.ssm_val_dim)
				return -EINVAL;

			if (load_conv1d_weight_f32(conv, cfg_.ssm_conv_kernel, cfg_.ssm_qkv_dim,
						   lw.ssm_conv1d_w) != 0)
				return -EINVAL;
		}

		/* FFN: MoE vs Dense SwiGLU */
		const bool layer_is_moe = cfg_.is_moe() &&
					  (resolve_tensor(store, pfx + "ffn_gate_inp.weight") != nullptr ||
					   !is_mtp);
		if (layer_is_moe) {
			return load_moe_weights(store, pfx, lw, false);
		}

		const TensorView *fg = resolve_tensor(store, pfx + "ffn_gate.weight");
		const TensorView *fu = resolve_tensor(store, pfx + "ffn_up.weight");
		const TensorView *fd = resolve_tensor(store, pfx + "ffn_down.weight");
		if (!fg || !fu || !fd)
			return -ENOENT;
		const uint32_t d_ff = cfg_.d_ff > 0u ? cfg_.d_ff : static_cast<uint32_t>(fg->dims[1]);
		if (validate_matrix_tensor(fg, cfg_.d_model, d_ff) != 0 ||
		    validate_matrix_tensor(fu, cfg_.d_model, d_ff) != 0 ||
		    validate_matrix_tensor(fd, d_ff, cfg_.d_model) != 0)
			return -EINVAL;

		lw.ffn_gate = *fg;
		lw.ffn_up   = *fu;
		lw.ffn_down = *fd;
		lw.is_moe   = false;
		return 0;
	}

	int load_mtp_block(const ModelStore &store)
	{
		uint32_t mtp_l = cfg_.mtp_layer_idx();
		if (!resolve_tensor(store, "blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight")) {
			if (resolve_tensor(store, "blk.0.nextn.eh_proj.weight"))
				mtp_l = 0u;
		}
		const std::string pfx = "blk." + std::to_string(mtp_l) + ".";

		const TensorView *eh = resolve_tensor(store, pfx + "nextn.eh_proj.weight");
		const TensorView *en = resolve_tensor(store, pfx + "nextn.enorm.weight");
		const TensorView *hn = resolve_tensor(store, pfx + "nextn.hnorm.weight");
		if (!eh || !en || !hn)
			return -ENOENT;

		if (load_tensor_f32(en, mtp_enorm_w_) != 0 ||
		    (mtp_enorm_w_.size() != cfg_.d_model && mtp_enorm_w_.size() != cfg_.residual_dim()))
			return -EINVAL;
		if (load_tensor_f32(hn, mtp_hnorm_w_) != 0 ||
		    (mtp_hnorm_w_.size() != cfg_.d_model && mtp_hnorm_w_.size() != cfg_.residual_dim()))
			return -EINVAL;

		const uint64_t expected_eh_in = eh->dims[0];
		const uint64_t expected_eh_out = eh->dims[1];

		if (const TensorView *shn = resolve_tensor(store, pfx + "nextn.shared_head_norm.weight")) {
			if (load_tensor_f32(shn, mtp_shared_head_norm_w_) != 0 ||
			    mtp_shared_head_norm_w_.size() != cfg_.d_model)
				return -EINVAL;
		}

		if (cfg_.has_mhc() &&
		    resolve_tensor(store, pfx + "nextn.hc_head_norm.weight") != nullptr) {
			int rc = load_hc_block(store, pfx + "nextn.hc_head_", false, mtp_hc_head_);
			if (rc != 0)
				return rc;
			mtp_has_hc_head_ = true;
		}

		int rc = load_layer(store, mtp_l, mtp_layer_, true);
		if (rc != 0)
			return rc;

		const bool per_stream_eh = (cfg_.has_mhc() && mtp_layer_.uses_mhc &&
					    mtp_enorm_w_.size() == cfg_.d_model &&
					    mtp_hnorm_w_.size() == cfg_.residual_dim() &&
					    expected_eh_in == 2u * static_cast<uint64_t>(cfg_.d_model) &&
					    expected_eh_out == cfg_.d_model);
		if ((!per_stream_eh &&
		     expected_eh_in != mtp_enorm_w_.size() + mtp_hnorm_w_.size() &&
		     expected_eh_in != 2u * static_cast<uint64_t>(cfg_.residual_dim())) ||
		    (expected_eh_out != cfg_.d_model && expected_eh_out != cfg_.residual_dim()))
			return -EINVAL;
		if (validate_matrix_tensor(eh, expected_eh_in, expected_eh_out) != 0)
			return -EINVAL;
		mtp_eh_proj_ = *eh;
		return 0;
	}

	void alloc_layer_state(const CpuLayerWeights &lw,
			       CpuLayerState &st,
			       uint32_t max_seq,
			       bool alloc_snapshots,
			       bool alloc_contiguous_kv) const
	{
		if (lw.kind == LayerKind::FullAttention) {
			if (alloc_contiguous_kv) {
				const size_t kv_elems = static_cast<size_t>(max_seq) *
							cfg_.n_kv_heads * cfg_.head_dim;
				st.k_cache.assign(kv_elems, 0u);
				st.v_cache.assign(kv_elems, 0u);
			} else {
				st.k_cache.clear();
				st.v_cache.clear();
			}
			if (lw.has_qsa && lw.qsa_kpool > 0u) {
				st.idx_k_raw.assign(static_cast<size_t>(max_seq) * cfg_.indexer_head_dim, 0.0f);
				const size_t max_blocks = static_cast<size_t>(max_seq / lw.qsa_kpool) + 1u;
				st.idx_k_pool.assign(max_blocks * cfg_.indexer_head_dim, 0.0f);
			}
		} else {
			const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
						 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
						 : 0u;
			const size_t conv_elems = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist;
			const size_t s_elems = static_cast<size_t>(cfg_.ssm_val_heads) *
					       cfg_.ssm_key_dim * cfg_.ssm_val_dim;
			st.conv_state.assign(conv_elems, 0.0f);
			st.delta_s.assign(s_elems, 0.0f);
			if (alloc_snapshots) {
				st.snap_conv_state.assign(conv_elems, 0.0f);
				st.snap_delta_s.assign(s_elems, 0.0f);
			} else {
				st.snap_conv_state.clear();
				st.snap_delta_s.clear();
			}
		}

		if (lw.has_ple) {
			const size_t dil = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
			const size_t ple_hist = (cfg_.ple_conv_kernel > 1u)
						? static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil
						: 0u;
			const size_t ple_elems = static_cast<size_t>(cfg_.residual_dim()) * ple_hist;
			st.ple_conv_state.assign(ple_elems, 0.0f);
			if (alloc_snapshots)
				st.snap_ple_conv_state.assign(ple_elems, 0.0f);
			else
				st.snap_ple_conv_state.clear();
		}
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
	}

	static void reset_layer_state(CpuLayerState &st)
	{
		std::fill(st.k_cache.begin(), st.k_cache.end(), uint16_t{0});
		std::fill(st.v_cache.begin(), st.v_cache.end(), uint16_t{0});
		std::fill(st.idx_k_raw.begin(), st.idx_k_raw.end(), 0.0f);
		std::fill(st.idx_k_pool.begin(), st.idx_k_pool.end(), 0.0f);
		std::fill(st.conv_state.begin(), st.conv_state.end(), 0.0f);
		std::fill(st.delta_s.begin(), st.delta_s.end(), 0.0f);
		std::fill(st.snap_conv_state.begin(), st.snap_conv_state.end(), 0.0f);
		std::fill(st.snap_delta_s.begin(), st.snap_delta_s.end(), 0.0f);
		std::fill(st.ple_conv_state.begin(), st.ple_conv_state.end(), 0.0f);
		std::fill(st.snap_ple_conv_state.begin(), st.snap_ple_conv_state.end(), 0.0f);
		st.hist_ssm_cursor = 0u;
		st.hist_ple_cursor = 0u;
	}

	/* ------------------------------------------------------------------ */
	/* mHC forward math                                                   */
	/* ------------------------------------------------------------------ */

	void run_hc_mix(const float *hidden,
			const CpuHcBlock &hc,
			uint32_t n_tokens,
			float *mixed_out,
			float *inject_out) const
	{
		const uint32_t d      = cfg_.d_model;
		const uint32_t mult   = cfg_.hc_mult;
		const uint32_t hc_dim = cfg_.residual_dim();
		const uint32_t rank   = cfg_.hc_low_rank;
		const float inv_hc    = 1.0f / static_cast<float>(mult);

		/* Per-stream RMSNorm */
		std::vector<float> xn(static_cast<size_t>(n_tokens) * hc_dim);
		for (uint32_t t = 0; t < n_tokens; t++) {
			for (uint32_t c = 0; c < mult; c++) {
				const size_t off = (static_cast<size_t>(t) * mult + c) * d;
				rmsnorm_vec(hidden + off, hc.norm_w.data() + static_cast<size_t>(c) * d,
					    xn.data() + off, d, cfg_.rms_eps);
			}
		}

		/* lo = silu((w_down @ xn) / hc) */
		std::vector<float> lo(static_cast<size_t>(n_tokens) * rank);
		matmul(xn.data(), n_tokens, hc.down, nullptr, lo.data());
		for (float &v : lo)
			v = silu_f32(v * inv_hc);

		/* gate = w_up @ lo */
		std::vector<float> gate(static_cast<size_t>(n_tokens) * hc_dim);
		matmul(lo.data(), n_tokens, hc.up, nullptr, gate.data());

		/* mixed[t, d] = (1 / hc) * sum_c(xn[t, c, d] * sigmoid(gate[t, c, d])) */
		for (uint32_t t = 0; t < n_tokens; t++) {
			float *dst = mixed_out + static_cast<size_t>(t) * d;
			std::memset(dst, 0, d * sizeof(float));
			for (uint32_t c = 0; c < mult; c++) {
				const size_t off = (static_cast<size_t>(t) * mult + c) * d;
				const float *xc = xn.data() + off;
				const float *gc = gate.data() + off;
				for (uint32_t i = 0; i < d; i++)
					dst[i] += xc[i] * sigmoid_f32(gc[i]);
			}
			for (uint32_t i = 0; i < d; i++)
				dst[i] *= inv_hc;
		}

		/* inject = (w_inject @ xn) / hc */
		if (inject_out && hc.has_inject) {
			matmul(xn.data(), n_tokens, hc.inject, nullptr, inject_out);
			const size_t n_inj = static_cast<size_t>(n_tokens) * mult;
			for (size_t i = 0; i < n_inj; i++)
				inject_out[i] *= inv_hc;
		}
	}

	void run_hc_combine(float *hidden,
			    const float *block_out,
			    const float *inject,
			    uint32_t n_tokens) const
	{
		const uint32_t d    = cfg_.d_model;
		const uint32_t mult = cfg_.hc_mult;
		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *bo = block_out + static_cast<size_t>(t) * d;
			for (uint32_t c = 0; c < mult; c++) {
				const float g = 2.0f * sigmoid_f32(inject[static_cast<size_t>(t) * mult + c]);
				float *dst = hidden + (static_cast<size_t>(t) * mult + c) * d;
				for (uint32_t i = 0; i < d; i++)
					dst[i] += g * bo[i];
			}
		}
	}

	/* ------------------------------------------------------------------ */
	/* PLE (Per-Layer N-Gram Hash Embeddings) forward math                */
	/* ------------------------------------------------------------------ */

	int run_ple(const CpuLayerWeights &lw,
		    CpuLayerState &st,
		    const std::vector<int32_t> &tok_hist,
		    float *hidden,
		    uint32_t pos,
		    uint32_t n_tokens,
		    bool record_history) const
	{
		if (!has_ple_embd_ || pos > tok_hist.size() ||
		    n_tokens > tok_hist.size() - pos)
			return -EINVAL;

		const uint32_t d       = cfg_.d_model;
		const uint32_t mult    = cfg_.hc_mult;
		const uint32_t hc_dim  = cfg_.residual_dim();
		const uint32_t ngram   = cfg_.ple_ngram_size;
		const uint32_t n_heads = cfg_.ple_n_heads;
		const uint32_t hdim    = cfg_.ple_head_dim;
		const uint32_t ple_in  = n_heads * hdim;
		const uint32_t kern    = cfg_.ple_conv_kernel;
		const uint32_t dil     = std::max<uint32_t>(1u, ngram);
		const uint32_t hist_len = (kern > 1u) ? ((kern - 1u) * dil) : 0u;
		const size_t row_bytes = ggml_row_nbytes(ple_embd_.type, hdim);
		const uint64_t ple_rows = ple_embd_.dims[1];

		std::vector<float> ple_emb(static_cast<size_t>(n_tokens) * ple_in, 0.0f);
		int rc = gather_ple_ngram_embeddings(cfg_, tok_hist, pos, n_tokens,
						     lw.ple_idx, ple_embd_.type,
						     ple_embd_.data, ple_rows,
						     row_bytes, ple_scale_,
						     ple_emb.data());
		if (rc != 0)
			return rc;

		std::vector<float> key(static_cast<size_t>(n_tokens) * hc_dim);
		std::vector<float> val(static_cast<size_t>(n_tokens) * d);
		matmul(ple_emb.data(), n_tokens, lw.ple_key, nullptr, key.data());
		matmul(ple_emb.data(), n_tokens, lw.ple_value, nullptr, val.data());

		std::vector<float> key_n(static_cast<size_t>(n_tokens) * hc_dim);
		std::vector<float> qry_n(static_cast<size_t>(n_tokens) * hc_dim);
		std::vector<float> gated(static_cast<size_t>(n_tokens) * hc_dim);
		std::vector<float> normed(static_cast<size_t>(n_tokens) * hc_dim);
		const float inv_sqrt_d = 1.0f / std::sqrtf(static_cast<float>(d));

		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *vt = val.data() + static_cast<size_t>(t) * d;
			for (uint32_t c = 0; c < mult; c++) {
				const size_t off = (static_cast<size_t>(t) * mult + c) * d;
				const float *wnk = lw.ple_norm_key.data() + static_cast<size_t>(c) * d;
				const float *wnq = lw.ple_norm_query.data() + static_cast<size_t>(c) * d;
				const float *wnc = lw.ple_norm_conv.data() + static_cast<size_t>(c) * d;

				rmsnorm_vec(key.data() + off, wnk, key_n.data() + off, d, cfg_.rms_eps);
				rmsnorm_vec(hidden + off, wnq, qry_n.data() + off, d, cfg_.rms_eps);

				float dot = 0.0f;
				for (uint32_t i = 0u; i < d; i++)
					dot += key_n[off + i] * qry_n[off + i];
				const float s = dot * inv_sqrt_d;
				const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
				const float g = sigmoid_f32(sgn * std::sqrtf(std::max(std::fabs(s), 1e-6f)));

				for (uint32_t i = 0u; i < d; i++)
					gated[off + i] = vt[i] * g;

				rmsnorm_vec(gated.data() + off, wnc, normed.data() + off, d, cfg_.rms_eps);
			}
		}

		/* Dilated causal depthwise conv1d + rolling state update + SiLU */
		std::vector<float> conv_out(static_cast<size_t>(n_tokens) * hc_dim);
		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *nt = normed.data() + static_cast<size_t>(t) * hc_dim;
			float *ct = conv_out.data() + static_cast<size_t>(t) * hc_dim;

			for (uint32_t ch = 0; ch < hc_dim; ch++) {
				const float *wc = lw.ple_conv1d_w.data() + static_cast<size_t>(ch) * kern;
				float acc = 0.0f;
				if (hist_len > 0u) {
					float *cs = st.ple_conv_state.data() + static_cast<size_t>(ch) * hist_len;
					for (uint32_t k = 0u; k + 1u < kern; k++) {
						const uint32_t tap = hist_len - (kern - 1u - k) * dil;
						acc += cs[tap] * wc[k];
					}
					acc += nt[ch] * wc[kern - 1u];
					for (uint32_t m = 0u; m + 1u < hist_len; m++)
						cs[m] = cs[m + 1u];
					cs[hist_len - 1u] = nt[ch];
				} else {
					acc = nt[ch] * wc[0];
				}
				ct[ch] = silu_f32(acc);
			}

			if (record_history) {
				const uint32_t slot = st.hist_ple_cursor;
				if (slot < st.hist_ple_conv.size())
					st.hist_ple_conv[slot] = st.ple_conv_state;
				st.hist_ple_cursor = slot + 1u;
			}
		}

		const size_t total = static_cast<size_t>(n_tokens) * hc_dim;
		for (size_t i = 0; i < total; i++)
			hidden[i] += gated[i] + conv_out[i];
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* QSA indexer block pooling helper                                   */
	/* ------------------------------------------------------------------ */

	void update_qsa_kpool(const CpuLayerWeights &lw,
			      CpuLayerState &st,
			      uint32_t pos,
			      uint32_t n_tokens) const
	{
		if (!lw.has_qsa || lw.qsa_kpool == 0u || cfg_.indexer_head_dim == 0u)
			return;
		const uint32_t kpool = lw.qsa_kpool;
		const uint32_t idx_hd = cfg_.indexer_head_dim;
		const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
						  ? cfg_.rotary_dim
						  : idx_hd;
		const float inv_kpool = 1.0f / static_cast<float>(kpool);

		const uint32_t b_start = pos / kpool;
		const uint32_t b_end   = (pos + n_tokens) / kpool;
		std::vector<float> mean_k(idx_hd);

		for (uint32_t b = b_start; b < b_end; b++) {
			std::fill(mean_k.begin(), mean_k.end(), 0.0f);
			for (uint32_t m = 0u; m < kpool; m++) {
				const float *rk = st.idx_k_raw.data() +
						  static_cast<size_t>(b * kpool + m) * idx_hd;
				for (uint32_t i = 0u; i < idx_hd; i++)
					mean_k[i] += rk[i];
			}
			for (uint32_t i = 0u; i < idx_hd; i++)
				mean_k[i] *= inv_kpool;

			float *dst = st.idx_k_pool.data() + static_cast<size_t>(b) * idx_hd;
			rmsnorm_vec(mean_k.data(), lw.indexer_k_norm.data(), dst, idx_hd, cfg_.rms_eps);
			apply_rope_vec(dst, idx_rdim, b * kpool, cfg_.rope_theta, true);
		}
	}

	/* ------------------------------------------------------------------ */
	/* FullAttention (paged quantized dense GQA + QSA sparse indexer)     */
	/* ------------------------------------------------------------------ */

	int run_full_attention_paged(size_t layer_idx,
				     uint32_t slot_id,
				     const float *x_norm,
				     uint32_t pos,
				     uint32_t n_tokens,
				     float *out_proj)
	{
		if (!has_full_attn_ || layer_idx >= paged_kv_layers_.size())
			return -EINVAL;
		const auto &lw = layers_[layer_idx];
		auto &st = slot_states_[slot_id][layer_idx];
		auto &pk = paged_kv_layers_[layer_idx];

		const uint32_t nh   = cfg_.n_heads;
		const uint32_t nkvh = cfg_.n_kv_heads;
		const uint32_t hd   = cfg_.head_dim;
		const uint32_t q_out_dim = lw.has_output_gate ? (2u * nh * hd) : (nh * hd);
		const uint32_t kv_dim    = nkvh * hd;

		std::vector<float> q_raw(static_cast<size_t>(n_tokens) * q_out_dim);
		std::vector<float> k_buf(static_cast<size_t>(n_tokens) * kv_dim);
		std::vector<float> v_buf(static_cast<size_t>(n_tokens) * kv_dim);

		matmul(x_norm, n_tokens, lw.attn_q, &lw.attn_q_bias, q_raw.data());
		matmul(x_norm, n_tokens, lw.attn_k, &lw.attn_k_bias, k_buf.data());
		matmul(x_norm, n_tokens, lw.attn_v, &lw.attn_v_bias, v_buf.data());

		std::vector<float> q_buf(static_cast<size_t>(n_tokens) * nh * hd);
		std::vector<float> gate_buf;
		if (lw.has_output_gate)
			gate_buf.resize(static_cast<size_t>(n_tokens) * nh * hd);

		for (uint32_t t = 0; t < n_tokens; t++) {
			const uint32_t cur_pos = pos + t;
			const uint32_t phys_blk = kv_pool_.lookup_block(slot_id, cur_pos >> kKvBlockShift);
			if (phys_blk == kInvalidKvBlock)
				return -EINVAL;
			const uint32_t off_in_blk = cur_pos & (kKvBlockSize - 1u);

			for (uint32_t h = 0; h < nh; h++) {
				float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
				if (lw.has_output_gate) {
					const float *src = q_raw.data() +
							   (static_cast<size_t>(t) * nh + h) * (2u * hd);
					std::memcpy(qh, src, hd * sizeof(float));
					float *gh = gate_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
					std::memcpy(gh, src + hd, hd * sizeof(float));
				} else {
					const float *src = q_raw.data() + (static_cast<size_t>(t) * nh + h) * hd;
					std::memcpy(qh, src, hd * sizeof(float));
				}

				if (!lw.attn_q_norm_w.empty())
					rmsnorm_vec(qh, lw.attn_q_norm_w.data(), qh, hd, cfg_.rms_eps);
				apply_rope(qh, cur_pos);
			}

			for (uint32_t kvh = 0; kvh < nkvh; kvh++) {
				float *kh = k_buf.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;
				const float *vh = v_buf.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;

				if (!lw.attn_k_norm_w.empty())
					rmsnorm_vec(kh, lw.attn_k_norm_w.data(), kh, hd, cfg_.rms_eps);
				apply_rope(kh, cur_pos);

				const uint64_t k_off = kv_pool_row_offset(
					phys_blk, kvh, off_in_blk, nkvh, k_row_bytes_);
				const uint64_t v_off = kv_pool_row_offset(
					phys_blk, kvh, off_in_blk, nkvh, v_row_bytes_);
				quantize_kv_row(kv_type_k_, kh, pk.k_pool.data() + k_off, hd);
				quantize_kv_row(kv_type_v_, vh, pk.v_pool.data() + v_off, hd);
			}
		}

		/* Optional QSA indexer key pooling & query projection */
		std::vector<float> q_idx;
		if (lw.has_qsa) {
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;
			const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
							  ? cfg_.rotary_dim
							  : idx_hd;

			std::vector<float> k_idx_raw(static_cast<size_t>(n_tokens) * idx_hd);
			matmul(x_norm, n_tokens, lw.indexer_k_proj, nullptr, k_idx_raw.data());
			std::memcpy(st.idx_k_raw.data() + static_cast<size_t>(pos) * idx_hd,
				    k_idx_raw.data(), k_idx_raw.size() * sizeof(float));
			update_qsa_kpool(lw, st, pos, n_tokens);

			q_idx.resize(static_cast<size_t>(n_tokens) * idx_nh * idx_hd);
			matmul(x_norm, n_tokens, lw.indexer_q_proj, nullptr, q_idx.data());
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t ih = 0; ih < idx_nh; ih++) {
					float *qi = q_idx.data() +
						    (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
					rmsnorm_vec(qi, lw.indexer_q_norm.data(), qi, idx_hd, cfg_.rms_eps);
					apply_rope_vec(qi, idx_rdim, pos + t, cfg_.rope_theta, true);
				}
			}
		}

		/* Causal GQA attention (dense or QSA top-K sparse) over paged KV pools */
		std::vector<float> attn_out(static_cast<size_t>(n_tokens) * nh * hd, 0.0f);
		std::vector<float> scores;
		std::vector<uint32_t> selected_pos;
		std::vector<std::pair<float, uint32_t>> blk_scores;
		const float scale = 1.0f / std::sqrtf(static_cast<float>(hd));
		const uint32_t gqa_ratio = (nkvh > 0u) ? (nh / nkvh) : 1u;

		for (uint32_t t = 0; t < n_tokens; t++) {
			const uint32_t seq_len = pos + t + 1u;
			const bool use_sparse = (lw.has_qsa && cfg_.indexer_top_k > 0u &&
						 lw.qsa_kpool > 0u &&
						 cfg_.indexer_top_k >= lw.qsa_kpool &&
						 seq_len > cfg_.indexer_top_k);

			if (use_sparse) {
				const uint32_t kpool = lw.qsa_kpool;
				const uint32_t idx_nh = cfg_.indexer_n_heads;
				const uint32_t idx_hd = cfg_.indexer_head_dim;
				const float idx_scale = 1.0f / std::sqrtf(static_cast<float>(idx_hd));
				const uint32_t n_complete = seq_len / kpool;
				const uint32_t n_select = std::min(n_complete, cfg_.indexer_top_k / kpool);

				blk_scores.resize(n_complete);
				for (uint32_t b = 0; b < n_complete; b++) {
					const float *kp = st.idx_k_pool.data() +
							  static_cast<size_t>(b) * idx_hd;
					float bscore = 0.0f;
					for (uint32_t ih = 0; ih < idx_nh; ih++) {
						const float *qi = q_idx.data() +
								  (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
						float dot = 0.0f;
						for (uint32_t i = 0; i < idx_hd; i++)
							dot += qi[i] * kp[i];
						if (dot > 0.0f)
							bscore += dot;
					}
					blk_scores[b] = {bscore * idx_scale, b};
				}

				if (n_select < n_complete) {
					std::partial_sort(
						blk_scores.begin(),
						blk_scores.begin() + static_cast<ptrdiff_t>(n_select),
						blk_scores.end(),
						[](const auto &a, const auto &b) {
							if (a.first != b.first)
								return a.first > b.first;
							return a.second < b.second;
						});
				}

				std::vector<uint32_t> chosen_blocks;
				chosen_blocks.reserve(n_select);
				for (uint32_t i = 0; i < n_select; i++)
					chosen_blocks.push_back(blk_scores[i].second);
				std::sort(chosen_blocks.begin(), chosen_blocks.end());

				selected_pos.clear();
				selected_pos.reserve(static_cast<size_t>(n_select) * kpool + (seq_len - n_complete * kpool));
				for (uint32_t b : chosen_blocks) {
					for (uint32_t m = 0; m < kpool; m++)
						selected_pos.push_back(b * kpool + m);
				}
				for (uint32_t s = n_complete * kpool; s < seq_len; s++)
					selected_pos.push_back(s);
			}

			const uint32_t n_attend = use_sparse ? static_cast<uint32_t>(selected_pos.size()) : seq_len;
			scores.resize(n_attend);

			for (uint32_t h = 0; h < nh; h++) {
				const uint32_t kvh = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
				const float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;

				float max_s = -std::numeric_limits<float>::infinity();
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const uint32_t s = use_sparse ? selected_pos[idx_s] : idx_s;
					const uint32_t phys_blk = kv_pool_.lookup_block(slot_id, s >> kKvBlockShift);
					if (phys_blk == kInvalidKvBlock)
						return -EINVAL;
					const uint32_t off_in_blk = s & (kKvBlockSize - 1u);
					const uint64_t k_off = kv_pool_row_offset(
						phys_blk, kvh, off_in_blk, nkvh, k_row_bytes_);
					const float sc = dot_kv_row(kv_type_k_, pk.k_pool.data() + k_off, qh, hd) * scale;
					scores[idx_s] = sc;
					if (sc > max_s)
						max_s = sc;
				}

				float sum_e = 0.0f;
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const float e = std::expf(scores[idx_s] - max_s);
					scores[idx_s] = e;
					sum_e += e;
				}
				const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

				float *oh = attn_out.data() + (static_cast<size_t>(t) * nh + h) * hd;
				std::memset(oh, 0, hd * sizeof(float));
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const uint32_t s = use_sparse ? selected_pos[idx_s] : idx_s;
					const float p = scores[idx_s] * inv_sum;
					const uint32_t phys_blk = kv_pool_.lookup_block(slot_id, s >> kKvBlockShift);
					const uint32_t off_in_blk = s & (kKvBlockSize - 1u);
					const uint64_t v_off = kv_pool_row_offset(
						phys_blk, kvh, off_in_blk, nkvh, v_row_bytes_);
					axpy_kv_row(kv_type_v_, pk.v_pool.data() + v_off, p, oh, hd);
				}

				if (lw.has_output_gate) {
					const float *gh = gate_buf.data() +
							  (static_cast<size_t>(t) * nh + h) * hd;
					for (uint32_t i = 0; i < hd; i++)
						oh[i] *= sigmoid_f32(gh[i]);
				}
			}
		}

		matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* FullAttention (contiguous FP16 for slot-0-only MTP state)          */
	/* ------------------------------------------------------------------ */

	int run_full_attention(const CpuLayerWeights &lw,
			       CpuLayerState &st,
			       const float *x_norm,
			       uint32_t pos,
			       uint32_t n_tokens,
			       float *out_proj) const
	{
		const uint32_t nh   = cfg_.n_heads;
		const uint32_t nkvh = cfg_.n_kv_heads;
		const uint32_t hd   = cfg_.head_dim;
		const uint32_t q_out_dim = lw.has_output_gate ? (2u * nh * hd) : (nh * hd);
		const uint32_t kv_dim    = nkvh * hd;

		std::vector<float> q_raw(static_cast<size_t>(n_tokens) * q_out_dim);
		std::vector<float> k_buf(static_cast<size_t>(n_tokens) * kv_dim);
		std::vector<float> v_buf(static_cast<size_t>(n_tokens) * kv_dim);

		matmul(x_norm, n_tokens, lw.attn_q, &lw.attn_q_bias, q_raw.data());
		matmul(x_norm, n_tokens, lw.attn_k, &lw.attn_k_bias, k_buf.data());
		matmul(x_norm, n_tokens, lw.attn_v, &lw.attn_v_bias, v_buf.data());

		std::vector<float> q_buf(static_cast<size_t>(n_tokens) * nh * hd);
		std::vector<float> gate_buf;
		if (lw.has_output_gate)
			gate_buf.resize(static_cast<size_t>(n_tokens) * nh * hd);

		for (uint32_t t = 0; t < n_tokens; t++) {
			const uint32_t cur_pos = pos + t;

			for (uint32_t h = 0; h < nh; h++) {
				float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
				if (lw.has_output_gate) {
					const float *src = q_raw.data() +
							   (static_cast<size_t>(t) * nh + h) * (2u * hd);
					std::memcpy(qh, src, hd * sizeof(float));
					float *gh = gate_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;
					std::memcpy(gh, src + hd, hd * sizeof(float));
				} else {
					const float *src = q_raw.data() + (static_cast<size_t>(t) * nh + h) * hd;
					std::memcpy(qh, src, hd * sizeof(float));
				}

				if (!lw.attn_q_norm_w.empty())
					rmsnorm_vec(qh, lw.attn_q_norm_w.data(), qh, hd, cfg_.rms_eps);
				apply_rope(qh, cur_pos);
			}

			for (uint32_t kvh = 0; kvh < nkvh; kvh++) {
				float *kh = k_buf.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;
				const float *vh = v_buf.data() + (static_cast<size_t>(t) * nkvh + kvh) * hd;

				if (!lw.attn_k_norm_w.empty())
					rmsnorm_vec(kh, lw.attn_k_norm_w.data(), kh, hd, cfg_.rms_eps);
				apply_rope(kh, cur_pos);

				const size_t dst_off = (static_cast<size_t>(cur_pos) * nkvh + kvh) * hd;
				for (uint32_t i = 0; i < hd; i++) {
					st.k_cache[dst_off + i] = f32_to_f16(kh[i]);
					st.v_cache[dst_off + i] = f32_to_f16(vh[i]);
				}
			}
		}

		/* Optional QSA indexer key pooling & query projection */
		std::vector<float> q_idx;
		if (lw.has_qsa) {
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;
			const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
							  ? cfg_.rotary_dim
							  : idx_hd;

			std::vector<float> k_idx_raw(static_cast<size_t>(n_tokens) * idx_hd);
			matmul(x_norm, n_tokens, lw.indexer_k_proj, nullptr, k_idx_raw.data());
			std::memcpy(st.idx_k_raw.data() + static_cast<size_t>(pos) * idx_hd,
				    k_idx_raw.data(), k_idx_raw.size() * sizeof(float));
			update_qsa_kpool(lw, st, pos, n_tokens);

			q_idx.resize(static_cast<size_t>(n_tokens) * idx_nh * idx_hd);
			matmul(x_norm, n_tokens, lw.indexer_q_proj, nullptr, q_idx.data());
			for (uint32_t t = 0; t < n_tokens; t++) {
				for (uint32_t ih = 0; ih < idx_nh; ih++) {
					float *qi = q_idx.data() +
						    (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
					rmsnorm_vec(qi, lw.indexer_q_norm.data(), qi, idx_hd, cfg_.rms_eps);
					apply_rope_vec(qi, idx_rdim, pos + t, cfg_.rope_theta, true);
				}
			}
		}

		/* Causal GQA attention (dense or QSA top-K sparse) */
		std::vector<float> attn_out(static_cast<size_t>(n_tokens) * nh * hd, 0.0f);
		std::vector<float> scores;
		std::vector<uint32_t> selected_pos;
		std::vector<std::pair<float, uint32_t>> blk_scores;
		const float scale = 1.0f / std::sqrtf(static_cast<float>(hd));
		const uint32_t gqa_ratio = (nkvh > 0u) ? (nh / nkvh) : 1u;

		for (uint32_t t = 0; t < n_tokens; t++) {
			const uint32_t seq_len = pos + t + 1u;
			const bool use_sparse = (lw.has_qsa && cfg_.indexer_top_k > 0u &&
						 lw.qsa_kpool > 0u &&
						 cfg_.indexer_top_k >= lw.qsa_kpool &&
						 seq_len > cfg_.indexer_top_k);

			if (use_sparse) {
				const uint32_t kpool = lw.qsa_kpool;
				const uint32_t idx_nh = cfg_.indexer_n_heads;
				const uint32_t idx_hd = cfg_.indexer_head_dim;
				const float idx_scale = 1.0f / std::sqrtf(static_cast<float>(idx_hd));
				const uint32_t n_complete = seq_len / kpool;
				const uint32_t n_select = std::min(n_complete, cfg_.indexer_top_k / kpool);

				blk_scores.resize(n_complete);
				for (uint32_t b = 0; b < n_complete; b++) {
					const float *kp = st.idx_k_pool.data() +
							  static_cast<size_t>(b) * idx_hd;
					float bscore = 0.0f;
					for (uint32_t ih = 0; ih < idx_nh; ih++) {
						const float *qi = q_idx.data() +
								  (static_cast<size_t>(t) * idx_nh + ih) * idx_hd;
						float dot = 0.0f;
						for (uint32_t i = 0; i < idx_hd; i++)
							dot += qi[i] * kp[i];
						if (dot > 0.0f)
							bscore += dot;
					}
					blk_scores[b] = {bscore * idx_scale, b};
				}

				if (n_select < n_complete) {
					std::partial_sort(
						blk_scores.begin(),
						blk_scores.begin() + static_cast<ptrdiff_t>(n_select),
						blk_scores.end(),
						[](const auto &a, const auto &b) {
							if (a.first != b.first)
								return a.first > b.first;
							return a.second < b.second;
						});
				}

				std::vector<uint32_t> chosen_blocks;
				chosen_blocks.reserve(n_select);
				for (uint32_t i = 0; i < n_select; i++)
					chosen_blocks.push_back(blk_scores[i].second);
				std::sort(chosen_blocks.begin(), chosen_blocks.end());

				selected_pos.clear();
				selected_pos.reserve(static_cast<size_t>(n_select) * kpool + (seq_len - n_complete * kpool));
				for (uint32_t b : chosen_blocks) {
					for (uint32_t m = 0; m < kpool; m++)
						selected_pos.push_back(b * kpool + m);
				}
				for (uint32_t s = n_complete * kpool; s < seq_len; s++)
					selected_pos.push_back(s);
			}

			const uint32_t n_attend = use_sparse ? static_cast<uint32_t>(selected_pos.size()) : seq_len;
			scores.resize(n_attend);

			for (uint32_t h = 0; h < nh; h++) {
				const uint32_t kvh = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
				const float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;

				float max_s = -std::numeric_limits<float>::infinity();
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const uint32_t s = use_sparse ? selected_pos[idx_s] : idx_s;
					const uint16_t *ks = st.k_cache.data() +
							     (static_cast<size_t>(s) * nkvh + kvh) * hd;
					float dot = 0.0f;
					for (uint32_t i = 0; i < hd; i++)
						dot += qh[i] * f16_to_f32(ks[i]);
					const float sc = dot * scale;
					scores[idx_s] = sc;
					if (sc > max_s)
						max_s = sc;
				}

				float sum_e = 0.0f;
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const float e = std::expf(scores[idx_s] - max_s);
					scores[idx_s] = e;
					sum_e += e;
				}
				const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

				float *oh = attn_out.data() + (static_cast<size_t>(t) * nh + h) * hd;
				std::memset(oh, 0, hd * sizeof(float));
				for (uint32_t idx_s = 0; idx_s < n_attend; idx_s++) {
					const uint32_t s = use_sparse ? selected_pos[idx_s] : idx_s;
					const float p = scores[idx_s] * inv_sum;
					const uint16_t *vs = st.v_cache.data() +
							     (static_cast<size_t>(s) * nkvh + kvh) * hd;
					for (uint32_t i = 0; i < hd; i++)
						oh[i] += p * f16_to_f32(vs[i]);
				}

				if (lw.has_output_gate) {
					const float *gh = gate_buf.data() +
							  (static_cast<size_t>(t) * nh + h) * hd;
					for (uint32_t i = 0; i < hd; i++)
						oh[i] *= sigmoid_f32(gh[i]);
				}
			}
		}

		matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* LinearAttention (Gated DeltaNet + per-token history ring)          */
	/* ------------------------------------------------------------------ */

	int run_linear_attention(const CpuLayerWeights &lw,
				 CpuLayerState &st,
				 const float *x_norm,
				 uint32_t n_tokens,
				 float *out_proj,
				 bool record_history) const
	{
		const uint32_t qkv_dim   = cfg_.ssm_qkv_dim;
		const uint32_t inner_dim = cfg_.ssm_inner_dim;
		const uint32_t k_heads   = cfg_.ssm_key_heads;
		const uint32_t v_heads   = cfg_.ssm_val_heads;
		const uint32_t k_dim     = cfg_.ssm_key_dim;
		const uint32_t v_dim     = cfg_.ssm_val_dim;
		const uint32_t conv_k    = cfg_.ssm_conv_kernel;
		const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
		const uint32_t qk_total  = k_heads * k_dim;
		const float    q_scale   = 1.0f / std::sqrtf(static_cast<float>(k_dim));

		std::vector<float> qkv_all(static_cast<size_t>(n_tokens) * qkv_dim);
		std::vector<float> z_all(static_cast<size_t>(n_tokens) * inner_dim);
		std::vector<float> a_all(static_cast<size_t>(n_tokens) * v_heads);
		std::vector<float> b_all(static_cast<size_t>(n_tokens) * v_heads);

		matmul(x_norm, n_tokens, lw.attn_qkv,  nullptr, qkv_all.data());
		matmul(x_norm, n_tokens, lw.attn_gate, nullptr, z_all.data());
		matmul(x_norm, n_tokens, lw.ssm_alpha, nullptr, a_all.data());
		matmul(x_norm, n_tokens, lw.ssm_beta,  nullptr, b_all.data());

		std::vector<float> qkv_conv(qkv_dim);
		std::vector<float> delta(v_dim);
		std::vector<float> y_head(v_dim);
		std::vector<float> y_out(static_cast<size_t>(n_tokens) * inner_dim);

		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *qkv_t = qkv_all.data() + static_cast<size_t>(t) * qkv_dim;
			const float *z_t   = z_all.data() + static_cast<size_t>(t) * inner_dim;
			const float *a_t   = a_all.data() + static_cast<size_t>(t) * v_heads;
			const float *b_t   = b_all.data() + static_cast<size_t>(t) * v_heads;

			/* 1. Depthwise causal conv1d + rolling state update + SiLU */
			for (uint32_t c = 0; c < qkv_dim; c++) {
				const float *wc = lw.ssm_conv1d_w.data() + static_cast<size_t>(c) * conv_k;
				float acc = 0.0f;
				if (conv_hist > 0u) {
					float *cs = st.conv_state.data() + static_cast<size_t>(c) * conv_hist;
					for (uint32_t m = 0; m < conv_hist; m++)
						acc += cs[m] * wc[m];
					acc += qkv_t[c] * wc[conv_hist];
					for (uint32_t m = 0; m + 1u < conv_hist; m++)
						cs[m] = cs[m + 1u];
					cs[conv_hist - 1u] = qkv_t[c];
				} else {
					acc = qkv_t[c] * wc[0];
				}
				qkv_conv[c] = silu_f32(acc);
			}

			/* 2 & 3. Split Q, K, V and L2-normalize Q, K (scale Q by 1/sqrt(k_dim)) */
			float *q_ptr = qkv_conv.data();
			float *k_ptr = qkv_conv.data() + qk_total;
			const float *v_ptr = qkv_conv.data() + 2u * qk_total;

			for (uint32_t kh = 0; kh < k_heads; kh++) {
				float *qh = q_ptr + static_cast<size_t>(kh) * k_dim;
				float *kh_p = k_ptr + static_cast<size_t>(kh) * k_dim;

				float q_ss = 0.0f;
				float k_ss = 0.0f;
				for (uint32_t i = 0; i < k_dim; i++) {
					q_ss += qh[i] * qh[i];
					k_ss += kh_p[i] * kh_p[i];
				}
				const float q_inv = q_scale / std::sqrtf(q_ss + 1e-6f);
				const float k_inv = 1.0f / std::sqrtf(k_ss + 1e-6f);
				for (uint32_t i = 0; i < k_dim; i++) {
					qh[i]   *= q_inv;
					kh_p[i] *= k_inv;
				}
			}

			/* 4. Per-head Gated DeltaNet recurrent update + gated RMSNorm */
			for (uint32_t vh = 0; vh < v_heads; vh++) {
				const uint32_t kh = (k_heads > 0u) ? (vh % k_heads) : 0u;
				const float *qh   = q_ptr + static_cast<size_t>(kh) * k_dim;
				const float *kh_p = k_ptr + static_cast<size_t>(kh) * k_dim;
				const float *vh_p = v_ptr + static_cast<size_t>(vh) * v_dim;

				const float a_in = a_t[vh] + lw.ssm_dt_bias[vh];
				const float sp   = (a_in > 20.0f) ? a_in : std::log1pf(std::expf(a_in));
				const float decay = std::expf(lw.ssm_a[vh] * sp);
				const float beta  = sigmoid_f32(b_t[vh]);

				float *S = st.delta_s.data() +
					   static_cast<size_t>(vh) * k_dim * v_dim;

				for (size_t idx = 0; idx < static_cast<size_t>(k_dim) * v_dim; idx++)
					S[idx] *= decay;

				for (uint32_t j = 0; j < v_dim; j++) {
					float s = 0.0f;
					for (uint32_t i = 0; i < k_dim; i++)
						s += S[static_cast<size_t>(i) * v_dim + j] * kh_p[i];
					delta[j] = beta * (vh_p[j] - s);
				}

				for (uint32_t i = 0; i < k_dim; i++) {
					const float ki = kh_p[i];
					float *Si = S + static_cast<size_t>(i) * v_dim;
					for (uint32_t j = 0; j < v_dim; j++)
						Si[j] += ki * delta[j];
				}

				for (uint32_t j = 0; j < v_dim; j++) {
					float s = 0.0f;
					for (uint32_t i = 0; i < k_dim; i++)
						s += S[static_cast<size_t>(i) * v_dim + j] * qh[i];
					y_head[j] = s;
				}

				float *yo = y_out.data() + static_cast<size_t>(t) * inner_dim +
					    static_cast<size_t>(vh) * v_dim;
				rmsnorm_vec(y_head.data(), lw.ssm_norm_w.data(), yo, v_dim, cfg_.rms_eps);
				const float *zh = z_t + static_cast<size_t>(vh) * v_dim;
				if (cfg_.ssm_gate_sigmoid) {
					for (uint32_t j = 0; j < v_dim; j++)
						yo[j] *= sigmoid_f32(zh[j]);
				} else {
					for (uint32_t j = 0; j < v_dim; j++)
						yo[j] *= silu_f32(zh[j]);
				}
			}

			/* Save post-token recurrent snapshot into history ring */
			if (record_history) {
				const uint32_t slot = st.hist_ssm_cursor;
				if (slot < st.hist_conv_state.size()) {
					st.hist_conv_state[slot] = st.conv_state;
					st.hist_delta_s[slot]    = st.delta_s;
				}
				st.hist_ssm_cursor = slot + 1u;
			}
		}

		matmul(y_out.data(), n_tokens, lw.ssm_out, nullptr, out_proj);
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Dense SwiGLU & MoE FFN                                             */
	/* ------------------------------------------------------------------ */

	void run_swiglu_ffn(const CpuLayerWeights &lw,
			    const float *x_norm,
			    uint32_t n_tokens,
			    float *out_ffn) const
	{
		const uint32_t d_ff = static_cast<uint32_t>(lw.ffn_gate.dims[1]);
		const size_t n_ff = static_cast<size_t>(n_tokens) * d_ff;
		std::vector<float> gate(n_ff);
		std::vector<float> up(n_ff);

		matmul(x_norm, n_tokens, lw.ffn_gate, nullptr, gate.data());
		matmul(x_norm, n_tokens, lw.ffn_up,   nullptr, up.data());

		for (size_t i = 0; i < n_ff; i++)
			gate[i] = silu_f32(gate[i]) * up[i];

		matmul(gate.data(), n_tokens, lw.ffn_down, nullptr, out_ffn);
	}

	void run_moe_router(const CpuLayerWeights &lw,
			    const float *x_norm,
			    uint32_t n_tokens,
			    std::vector<int32_t> &exp_ids,
			    std::vector<float> &exp_weights) const
	{
		const uint32_t n_exp = cfg_.n_experts;
		const uint32_t top_k = cfg_.n_experts_used;

		std::vector<float> logits(static_cast<size_t>(n_tokens) * n_exp);
		matmul(x_norm, n_tokens, lw.ffn_gate_inp, nullptr, logits.data());

		exp_ids.resize(static_cast<size_t>(n_tokens) * top_k);
		exp_weights.resize(static_cast<size_t>(n_tokens) * top_k);

		std::vector<std::pair<float, uint32_t>> probs(n_exp);
		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *lt = logits.data() + static_cast<size_t>(t) * n_exp;
			float max_l = -std::numeric_limits<float>::infinity();
			for (uint32_t e = 0; e < n_exp; e++) {
				if (lt[e] > max_l)
					max_l = lt[e];
			}
			float sum_p = 0.0f;
			for (uint32_t e = 0; e < n_exp; e++) {
				const float p = std::expf(lt[e] - max_l);
				probs[e] = {p, e};
				sum_p += p;
			}
			const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
			for (uint32_t e = 0; e < n_exp; e++)
				probs[e].first *= inv_sum;

			std::partial_sort(probs.begin(),
					  probs.begin() + static_cast<ptrdiff_t>(top_k),
					  probs.end(),
					  [](const auto &a, const auto &b) {
						  if (a.first != b.first)
							  return a.first > b.first;
						  return a.second < b.second;
					  });

			float top_sum = 0.0f;
			for (uint32_t k = 0; k < top_k; k++)
				top_sum += probs[k].first;
			const float norm_scale = (cfg_.expert_weights_norm && top_sum > 0.0f)
							 ? (cfg_.expert_weights_scale / top_sum)
							 : cfg_.expert_weights_scale;

			for (uint32_t k = 0; k < top_k; k++) {
				exp_ids[static_cast<size_t>(t) * top_k + k] =
					static_cast<int32_t>(probs[k].second);
				exp_weights[static_cast<size_t>(t) * top_k + k] =
					probs[k].first * norm_scale;
			}
		}
	}

	void run_moe_routed_subset(const CpuLayerWeights &lw,
				   const float *x_norm,
				   uint32_t n_tokens,
				   const int32_t *exp_ids,
				   const float *exp_weights,
				   uint32_t own_start,
				   uint32_t own_end,
				   float *out_acc) const
	{
		const uint32_t d        = cfg_.d_model;
		const uint32_t top_k    = cfg_.n_experts_used;
		const uint32_t d_ff_exp = lw.d_ff_expert;

		std::vector<float> gate(d_ff_exp);
		std::vector<float> up(d_ff_exp);
		std::vector<float> down(d);

		for (uint32_t t = 0; t < n_tokens; t++) {
			const float *xt = x_norm + static_cast<size_t>(t) * d;
			float *yt = out_acc + static_cast<size_t>(t) * d;

			for (uint32_t k = 0; k < top_k; k++) {
				const int32_t eid_i = exp_ids[static_cast<size_t>(t) * top_k + k];
				if (eid_i < 0)
					continue;
				const uint32_t eid = static_cast<uint32_t>(eid_i);
				if (eid < own_start || eid >= own_end)
					continue;
				const float w = exp_weights[static_cast<size_t>(t) * top_k + k];

				TensorView wg, wu;
				if (lw.fused_gate_up_exps) {
					wg = expert_slice_2d(lw.ffn_gate_up_exps, eid, 0u, d_ff_exp);
					wu = expert_slice_2d(lw.ffn_gate_up_exps, eid, d_ff_exp, d_ff_exp);
				} else {
					wg = expert_slice_2d(lw.ffn_gate_exps, eid);
					wu = expert_slice_2d(lw.ffn_up_exps, eid);
				}
				TensorView wd = expert_slice_2d(lw.ffn_down_exps, eid);

				matmul(xt, 1u, wg, nullptr, gate.data());
				matmul(xt, 1u, wu, nullptr, up.data());
				for (uint32_t i = 0; i < d_ff_exp; i++)
					gate[i] = silu_f32(gate[i]) * up[i];
				matmul(gate.data(), 1u, wd, nullptr, down.data());

				for (uint32_t i = 0; i < d; i++)
					yt[i] += w * down[i];
			}
		}
	}

	void accumulate_shared_expert(const CpuLayerWeights &lw,
				      const float *x_norm,
				      uint32_t n_tokens,
				      float *out_acc) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t d_ff_sh = lw.d_ff_shared;
		const size_t n_ff = static_cast<size_t>(n_tokens) * d_ff_sh;

		std::vector<float> sg(n_ff);
		std::vector<float> su(n_ff);
		std::vector<float> sd(static_cast<size_t>(n_tokens) * d);

		matmul(x_norm, n_tokens, lw.ffn_gate_shexp, nullptr, sg.data());
		matmul(x_norm, n_tokens, lw.ffn_up_shexp,   nullptr, su.data());
		for (size_t i = 0; i < n_ff; i++)
			sg[i] = silu_f32(sg[i]) * su[i];
		matmul(sg.data(), n_tokens, lw.ffn_down_shexp, nullptr, sd.data());

		for (uint32_t t = 0; t < n_tokens; t++) {
			float scale = 1.0f;
			if (lw.ffn_gate_inp_shexp.size() == d) {
				const float *xt = x_norm + static_cast<size_t>(t) * d;
				float dot = 0.0f;
				for (uint32_t i = 0; i < d; i++)
					dot += xt[i] * lw.ffn_gate_inp_shexp[i];
				scale = sigmoid_f32(dot);
			}
			float *yt = out_acc + static_cast<size_t>(t) * d;
			const float *sdt = sd.data() + static_cast<size_t>(t) * d;
			for (uint32_t i = 0; i < d; i++)
				yt[i] += scale * sdt[i];
		}
	}

	void run_moe_ffn(const CpuLayerWeights &lw,
			 const float *x_norm,
			 uint32_t n_tokens,
			 uint32_t exp_start,
			 uint32_t exp_end,
			 float *out_ffn) const
	{
		const uint32_t d = cfg_.d_model;
		std::memset(out_ffn, 0, static_cast<size_t>(n_tokens) * d * sizeof(float));

		std::vector<int32_t> exp_ids;
		std::vector<float> exp_weights;
		run_moe_router(lw, x_norm, n_tokens, exp_ids, exp_weights);

		run_moe_routed_subset(lw, x_norm, n_tokens,
				      exp_ids.data(), exp_weights.data(),
				      exp_start, exp_end, out_ffn);

		if (lw.has_shared_expert)
			accumulate_shared_expert(lw, x_norm, n_tokens, out_ffn);
	}

	ModelConfig cfg_;
	uint32_t    layer_start_  = 0u;
	uint32_t    layer_end_    = 0u;
	uint32_t    exp_start_    = 0u;
	uint32_t    exp_end_      = 0u;
	bool        experts_only_ = false;
	uint32_t    max_seq_len_  = 0u;
	bool        has_embed_    = false;
	bool        has_head_     = false;

	/* Zero-replay recurrent history ring config */
	bool        recurrent_history_enabled_ = false;
	uint32_t    recurrent_history_slots_   = 0u;

	/* Core weights */
	TensorView                               token_embd_;
	TensorView                               lm_head_;
	std::vector<float>                       output_norm_w_;
	CpuHcBlock                               output_hc_head_;
	std::vector<CpuLayerWeights>             layers_;
	std::vector<CpuPagedKvLayer>             paged_kv_layers_;
	KvBlockPool                              kv_pool_;
	bool                                     has_full_attn_ = false;
	KvCacheType                              kv_type_k_     = KvCacheType::F16;
	KvCacheType                              kv_type_v_     = KvCacheType::F16;
	size_t                                   k_row_bytes_   = 0u;
	size_t                                   v_row_bytes_   = 0u;
	std::vector<std::vector<CpuLayerState>>  slot_states_;
	std::vector<float>                       hidden_;

	/* PLE shared table & per-slot token history */
	TensorView                        ple_embd_;
	bool                              has_ple_embd_ = false;
	float                             ple_scale_    = 1.0f;
	std::vector<std::vector<int32_t>> slot_ple_tok_hist_;

	/* Expert-split staged scratch */
	uint32_t             split_layer_    = 0xFFFFFFFFu;
	uint32_t             split_n_tokens_ = 0u;
	std::vector<float>   split_x_norm_;
	std::vector<float>   split_ffn_inject_;
	std::vector<int32_t> split_exp_ids_;
	std::vector<float>   split_exp_weights_;
	std::vector<float>   split_local_out_;

	/* Native MTP (nextn) weights & state */
	bool                 has_mtp_         = false;
	bool                 mtp_has_hc_head_ = false;
	TensorView           mtp_eh_proj_;
	std::vector<float>   mtp_enorm_w_;
	std::vector<float>   mtp_hnorm_w_;
	std::vector<float>   mtp_shared_head_norm_w_;
	CpuHcBlock           mtp_hc_head_;
	CpuLayerWeights      mtp_layer_;
	CpuLayerState        mtp_state_;
	std::vector<float>   h_nextn_;
	uint32_t             h_nextn_tokens_ = 0u;
	std::vector<float>   mtp_h_nextn_;

	std::unique_ptr<SimplePool> pool_;

	/* Owned buffers for materialized MLX safetensors weights */
	mutable std::deque<std::vector<uint8_t>>                 owned_blobs_;
	mutable std::deque<TensorView>                           materialized_views_;
	mutable std::unordered_map<std::string, const TensorView *> resolved_cache_;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_cpu_backend()
{
	return std::make_unique<CpuRefBackend>();
}

} /* namespace cinder */
