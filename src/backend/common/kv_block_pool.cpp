/*
 * Cinder Stage 2b.4: engine/kv_block_pool.cpp
 *
 * Standalone paged KV block allocator with SplitMix64 content-addressed
 * full-block CoW prefix sharing and O(1) warm-block LRU eviction.
 */

#include "backend/common/kv_block_pool.h"
#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cinder {

namespace {

inline uint64_t splitmix64(uint64_t x)
{
	x += 0x9E3779B97F4A7C15ULL;
	x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
	x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
	return x ^ (x >> 31);
}

inline uint8_t kv_f32_to_fp8_e4m3fn(float v)
{
	if (std::isnan(v))
		return 0x00u;
	return f32_to_fp8_e4m3fn(v);
}

inline void fwht32_inplace(float v[32])
{
	for (uint32_t len = 1u; len < 32u; len <<= 1) {
		const uint32_t step = len << 1;
		for (uint32_t i = 0u; i < 32u; i += step) {
			for (uint32_t j = 0u; j < len; j++) {
				const float a = v[i + j];
				const float b = v[i + j + len];
				v[i + j]       = a + b;
				v[i + j + len] = a - b;
			}
		}
	}
	for (uint32_t j = 0u; j < 32u; j++)
		v[j] *= kTq32InvSqrt;
}

inline void rht32_forward_block(float v[32])
{
	for (uint32_t j = 0u; j < 32u; j++) {
		if (((kTq32SignMask >> j) & 1u) != 0u)
			v[j] = -v[j];
	}
	fwht32_inplace(v);
}

inline void rht32_inverse_block(float v[32])
{
	fwht32_inplace(v);
	for (uint32_t j = 0u; j < 32u; j++) {
		if (((kTq32SignMask >> j) & 1u) != 0u)
			v[j] = -v[j];
	}
}

inline uint8_t tq4_quant_idx(float z)
{
	const float az = std::fabs(z);
	uint8_t mag = 0u;
	if (az < 1.09930f) {
		if (az < 0.52245f)
			mag = (az < 0.25825f) ? 0u : 1u;
		else
			mag = (az < 0.79960f) ? 2u : 3u;
	} else {
		if (az < 1.84350f)
			mag = (az < 1.43710f) ? 4u : 5u;
		else
			mag = (az < 2.40080f) ? 6u : 7u;
	}
	return (z < 0.0f) ? static_cast<uint8_t>(7u - mag) : static_cast<uint8_t>(8u + mag);
}

inline uint8_t tq3_quant_idx(float z)
{
	const float az = std::fabs(z);
	uint8_t mag = 0u;
	if (az < 1.04995f)
		mag = (az < 0.50055f) ? 0u : 1u;
	else
		mag = (az < 1.74790f) ? 2u : 3u;
	return (z < 0.0f) ? static_cast<uint8_t>(3u - mag) : static_cast<uint8_t>(4u + mag);
}

inline uint8_t tq3_unpack_idx(const uint8_t *qs, uint32_t j)
{
	const uint32_t bit = j * 3u;
	const uint32_t bi  = bit >> 3;
	const uint32_t sh  = bit & 7u;
	const uint32_t pair = static_cast<uint32_t>(qs[bi]) |
			      ((bi + 1u < 12u) ? (static_cast<uint32_t>(qs[bi + 1u]) << 8) : 0u);
	return static_cast<uint8_t>((pair >> sh) & 7u);
}

} /* anonymous namespace */

void kv_rht32_forward(float *v, uint32_t n)
{
	const uint32_t ng = n / 32u;
	for (uint32_t g = 0u; g < ng; g++)
		rht32_forward_block(v + static_cast<size_t>(g) * 32u);
}

void kv_rht32_inverse(float *v, uint32_t n)
{
	const uint32_t ng = n / 32u;
	for (uint32_t g = 0u; g < ng; g++)
		rht32_inverse_block(v + static_cast<size_t>(g) * 32u);
}

void quantize_kv_row(KvCacheType t, const float *src, uint8_t *dst, uint32_t hd)
{
	switch (t) {
	case KvCacheType::F16:
		for (uint32_t i = 0u; i < hd; i++)
			write_u16_le(dst + static_cast<size_t>(i) * 2u, f32_to_f16(src[i]));
		return;

	case KvCacheType::BF16:
		for (uint32_t i = 0u; i < hd; i++)
			write_u16_le(dst + static_cast<size_t>(i) * 2u, f32_to_bf16(src[i]));
		return;

	case KvCacheType::F8_E4M3:
		for (uint32_t i = 0u; i < hd; i++)
			dst[i] = kv_f32_to_fp8_e4m3fn(src[i]);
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

	case KvCacheType::TQ4: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			float y[32];
			for (uint32_t j = 0u; j < 32u; j++) {
				const float v = src[static_cast<size_t>(g) * 32u + j];
				y[j] = std::isfinite(v) ? v : 0.0f;
			}
			rht32_forward_block(y);
			float sum_sq = 0.0f;
			for (uint32_t j = 0u; j < 32u; j++) {
				if (!std::isfinite(y[j]))
					y[j] = 0.0f;
				sum_sq += y[j] * y[j];
			}
			const float    sigma  = std::sqrt(sum_sq * (1.0f / 32.0f));
			const uint16_t d_bits = std::isnan(sigma) ? 0u
						: (!(sigma < 65504.0f) ? 0x7BFFu : f32_to_f16(sigma));
			const float    d      = f16_to_f32(d_bits);
			const float    id     = (d >= 1e-30f) ? (1.0f / d) : 0.0f;
			uint8_t *blk = dst + static_cast<size_t>(g) * 18u;
			write_u16_le(blk, d_bits);
			uint8_t *qs = blk + 2u;
			for (uint32_t j = 0u; j < 16u; j++) {
				const uint8_t lo = tq4_quant_idx(y[j] * id);
				const uint8_t hi = tq4_quant_idx(y[j + 16u] * id);
				qs[j] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
			}
		}
		return;
	}

	case KvCacheType::TQ3: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			float y[32];
			for (uint32_t j = 0u; j < 32u; j++) {
				const float v = src[static_cast<size_t>(g) * 32u + j];
				y[j] = std::isfinite(v) ? v : 0.0f;
			}
			rht32_forward_block(y);
			float sum_sq = 0.0f;
			for (uint32_t j = 0u; j < 32u; j++) {
				if (!std::isfinite(y[j]))
					y[j] = 0.0f;
				sum_sq += y[j] * y[j];
			}
			const float    sigma  = std::sqrt(sum_sq * (1.0f / 32.0f));
			const uint16_t d_bits = std::isnan(sigma) ? 0u
						: (!(sigma < 65504.0f) ? 0x7BFFu : f32_to_f16(sigma));
			const float    d      = f16_to_f32(d_bits);
			const float    id     = (d >= 1e-30f) ? (1.0f / d) : 0.0f;
			uint8_t *blk = dst + static_cast<size_t>(g) * 14u;
			write_u16_le(blk, d_bits);
			uint8_t *qs = blk + 2u;
			std::memset(qs, 0, 12u);
			for (uint32_t j = 0u; j < 32u; j++) {
				const uint32_t idx = tq3_quant_idx(y[j] * id);
				const uint32_t bit = j * 3u;
				const uint32_t bi  = bit >> 3;
				const uint32_t sh  = bit & 7u;
				qs[bi] = static_cast<uint8_t>(qs[bi] | ((idx << sh) & 0xFFu));
				if (sh > 5u)
					qs[bi + 1u] = static_cast<uint8_t>(qs[bi + 1u] | (idx >> (8u - sh)));
			}
		}
		return;
	}
	}
}

void dequantize_kv_row(KvCacheType t, const uint8_t *row, float *dst, uint32_t hd)
{
	switch (t) {
	case KvCacheType::F16:
		for (uint32_t i = 0u; i < hd; i++)
			dst[i] = f16_to_f32(read_u16_le(row + static_cast<size_t>(i) * 2u));
		return;

	case KvCacheType::BF16:
		for (uint32_t i = 0u; i < hd; i++)
			dst[i] = bf16_to_f32(read_u16_le(row + static_cast<size_t>(i) * 2u));
		return;

	case KvCacheType::F8_E4M3:
		for (uint32_t i = 0u; i < hd; i++)
			dst[i] = fp8_e4m3fn_to_f32(row[i]);
		return;

	case KvCacheType::Q8_0: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 34u;
			const float d = f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			float *out = dst + static_cast<size_t>(g) * 32u;
			for (uint32_t j = 0u; j < 32u; j++)
				out[j] = d * static_cast<float>(qs[j]);
		}
		return;
	}

	case KvCacheType::Q4_0: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			float *out = dst + static_cast<size_t>(g) * 32u;
			for (uint32_t j = 0u; j < 16u; j++) {
				out[j]       = d * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8);
				out[j + 16u] = d * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8);
			}
		}
		return;
	}

	case KvCacheType::TQ4: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			float *out = dst + static_cast<size_t>(g) * 32u;
			for (uint32_t j = 0u; j < 16u; j++) {
				out[j]       = d * kTq4Centroids[qs[j] & 0x0Fu];
				out[j + 16u] = d * kTq4Centroids[qs[j] >> 4];
			}
			rht32_inverse_block(out);
		}
		return;
	}

	case KvCacheType::TQ3: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 14u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			float *out = dst + static_cast<size_t>(g) * 32u;
			for (uint32_t j = 0u; j < 32u; j++)
				out[j] = d * kTq3Centroids[tq3_unpack_idx(qs, j)];
			rht32_inverse_block(out);
		}
		return;
	}
	}
}

float dot_kv_row_rotated(KvCacheType t, const uint8_t *row, const float *q_rot, uint32_t hd)
{
	float sum = 0.0f;
	switch (t) {
	case KvCacheType::F16:
		for (uint32_t i = 0u; i < hd; i++)
			sum += q_rot[i] * f16_to_f32(read_u16_le(row + static_cast<size_t>(i) * 2u));
		return sum;

	case KvCacheType::BF16:
		for (uint32_t i = 0u; i < hd; i++)
			sum += q_rot[i] * bf16_to_f32(read_u16_le(row + static_cast<size_t>(i) * 2u));
		return sum;

	case KvCacheType::F8_E4M3:
		for (uint32_t i = 0u; i < hd; i++)
			sum += q_rot[i] * fp8_e4m3fn_to_f32(row[i]);
		return sum;

	case KvCacheType::Q8_0: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 34u;
			const float d = f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			const float *qg = q_rot + static_cast<size_t>(g) * 32u;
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
			const float *qg = q_rot + static_cast<size_t>(g) * 32u;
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

	case KvCacheType::TQ4: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			const float *qg = q_rot + static_cast<size_t>(g) * 32u;
			float bsum = 0.0f;
			for (uint32_t j = 0u; j < 16u; j++) {
				bsum += qg[j] * kTq4Centroids[qs[j] & 0x0Fu] +
					qg[j + 16u] * kTq4Centroids[qs[j] >> 4];
			}
			sum += d * bsum;
		}
		return sum;
	}

	case KvCacheType::TQ3: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 14u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			const float *qg = q_rot + static_cast<size_t>(g) * 32u;
			float bsum = 0.0f;
			for (uint32_t j = 0u; j < 32u; j++)
				bsum += qg[j] * kTq3Centroids[tq3_unpack_idx(qs, j)];
			sum += d * bsum;
		}
		return sum;
	}
	}
	return 0.0f;
}

void axpy_kv_row_rotated(KvCacheType t, const uint8_t *row, float w, float *acc_rot, uint32_t hd)
{
	switch (t) {
	case KvCacheType::F16:
		for (uint32_t i = 0u; i < hd; i++)
			acc_rot[i] += w * f16_to_f32(read_u16_le(row + static_cast<size_t>(i) * 2u));
		return;

	case KvCacheType::BF16:
		for (uint32_t i = 0u; i < hd; i++)
			acc_rot[i] += w * bf16_to_f32(read_u16_le(row + static_cast<size_t>(i) * 2u));
		return;

	case KvCacheType::F8_E4M3:
		for (uint32_t i = 0u; i < hd; i++)
			acc_rot[i] += w * fp8_e4m3fn_to_f32(row[i]);
		return;

	case KvCacheType::Q8_0: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 34u;
			const float wd = w * f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			float *ag = acc_rot + static_cast<size_t>(g) * 32u;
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
			float *ag = acc_rot + static_cast<size_t>(g) * 32u;
			for (uint32_t j = 0u; j < 16u; j++) {
				const int q0 = static_cast<int>(qs[j] & 0x0Fu) - 8;
				const int q1 = static_cast<int>(qs[j] >> 4) - 8;
				ag[j]       += wd * static_cast<float>(q0);
				ag[j + 16u] += wd * static_cast<float>(q1);
			}
		}
		return;
	}

	case KvCacheType::TQ4: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 18u;
			const float wd = w * f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			float *ag = acc_rot + static_cast<size_t>(g) * 32u;
			for (uint32_t j = 0u; j < 16u; j++) {
				ag[j]       += wd * kTq4Centroids[qs[j] & 0x0Fu];
				ag[j + 16u] += wd * kTq4Centroids[qs[j] >> 4];
			}
		}
		return;
	}

	case KvCacheType::TQ3: {
		const uint32_t ng = hd / 32u;
		for (uint32_t g = 0u; g < ng; g++) {
			const uint8_t *blk = row + static_cast<size_t>(g) * 14u;
			const float wd = w * f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			float *ag = acc_rot + static_cast<size_t>(g) * 32u;
			for (uint32_t j = 0u; j < 32u; j++)
				ag[j] += wd * kTq3Centroids[tq3_unpack_idx(qs, j)];
		}
		return;
	}
	}
}

float dot_kv_row(KvCacheType t, const uint8_t *row, const float *q, uint32_t hd)
{
	if (!kv_type_is_rotated(t))
		return dot_kv_row_rotated(t, row, q, hd);
	float sum = 0.0f;
	const uint32_t ng = hd / 32u;
	const size_t blk_bytes = (t == KvCacheType::TQ4) ? 18u : 14u;
	for (uint32_t g = 0u; g < ng; g++) {
		float qr[32];
		std::memcpy(qr, q + static_cast<size_t>(g) * 32u, sizeof(qr));
		rht32_forward_block(qr);
		sum += dot_kv_row_rotated(t, row + static_cast<size_t>(g) * blk_bytes, qr, 32u);
	}
	return sum;
}

void axpy_kv_row(KvCacheType t, const uint8_t *row, float w, float *acc, uint32_t hd)
{
	if (!kv_type_is_rotated(t)) {
		axpy_kv_row_rotated(t, row, w, acc, hd);
		return;
	}
	const uint32_t ng = hd / 32u;
	const size_t blk_bytes = (t == KvCacheType::TQ4) ? 18u : 14u;
	for (uint32_t g = 0u; g < ng; g++) {
		float dec[32];
		dequantize_kv_row(t, row + static_cast<size_t>(g) * blk_bytes, dec, 32u);
		float *ag = acc + static_cast<size_t>(g) * 32u;
		for (uint32_t j = 0u; j < 32u; j++)
			ag[j] += w * dec[j];
	}
}
uint64_t hash_kv_block(uint64_t parent_hash, const int32_t *tokens_16)
{
	uint64_t h = splitmix64(parent_hash ^ kKvHashSeed);
	if (!tokens_16)
		return h;
	for (uint32_t i = 0u; i < kKvBlockSize; i++) {
		const uint64_t t = static_cast<uint32_t>(tokens_16[i]);
		h = splitmix64(h ^ (t + (static_cast<uint64_t>(i) << 32)));
	}
	return h;
}

int KvBlockPool::init(uint32_t max_slots, uint32_t max_seq_len, uint32_t num_blocks,
                      KvCacheType kv_type_k, KvCacheType kv_type_v, uint32_t max_blocks)
{
	if (max_slots == 0u || max_slots > kMaxBatchSlots || max_seq_len == 0u ||
	    num_blocks == 0u || (max_blocks > 0u && max_blocks < num_blocks) ||
	    !kv_type_is_valid(kv_type_k) || !kv_type_is_valid(kv_type_v))
		return -EINVAL;

	const uint32_t blks_per_slot = blocks_for_tokens(max_seq_len);
	if (blks_per_slot == 0u)
		return -EINVAL;

	max_slots_           = max_slots;
	max_seq_len_         = max_seq_len;
	max_blocks_per_slot_ = blks_per_slot;
	num_blocks_          = num_blocks;
	initial_blocks_ = num_blocks;
	max_blocks_ = (max_blocks > 0u) ? max_blocks : num_blocks;
	grow_count_ = 0u;
	kv_type_k_           = kv_type_k;
	kv_type_v_           = kv_type_v;

	block_tables_.assign(static_cast<size_t>(max_slots_) * max_blocks_per_slot_, kInvalidKvBlock);
	slot_num_blocks_.assign(max_slots_, 0u);
	slot_dirty_.assign(max_slots_, DirtyRange{});
	any_dirty_ = false;

	meta_.assign(num_blocks_, BlockMeta{});
	free_list_.clear();
	free_list_.reserve(num_blocks_);
	for (uint32_t b = num_blocks_; b-- > 0u;)
		free_list_.push_back(b);

	warm_head_   = kInvalidKvBlock;
	warm_tail_   = kInvalidKvBlock;
	used_blocks_ = 0u;
	warm_blocks_ = 0u;
	shared_hits_ = 0u;
	evictions_   = 0u;
	hash_to_block_.clear();
	hash_to_block_.reserve(num_blocks_);
	return 0;
}

int KvBlockPool::grow(uint32_t new_num_blocks)
{
	if (num_blocks_ == 0u || new_num_blocks <= num_blocks_ || new_num_blocks > max_blocks_)
		return -EINVAL;

	const uint32_t old_num = num_blocks_;
	const uint32_t added = new_num_blocks - old_num;
	meta_.resize(new_num_blocks);
	free_list_.reserve(free_list_.size() + added);
	/* Push in descending order so pop_back() yields lower physical block IDs first. */
	for (uint32_t b = new_num_blocks; b > old_num; b--)
		free_list_.push_back(b - 1u);

	num_blocks_ = new_num_blocks;
	grow_count_++;
	return 0;
}

void KvBlockPool::clamp_max_blocks(uint32_t new_max_blocks)
{
	if (new_max_blocks < num_blocks_)
		new_max_blocks = num_blocks_;
	if (new_max_blocks < max_blocks_)
		max_blocks_ = new_max_blocks;
}

void KvBlockPool::reset_all()
{
	if (max_slots_ == 0u || num_blocks_ == 0u)
		return;

	for (uint32_t s = 0u; s < max_slots_; s++) {
		const uint32_t old_n = slot_num_blocks_[s];
		if (old_n > 0u) {
			const size_t base = static_cast<size_t>(s) * max_blocks_per_slot_;
			for (uint32_t b = 0u; b < old_n; b++) {
				block_tables_[base + b] = kInvalidKvBlock;
				mark_dirty(s, b);
			}
			slot_num_blocks_[s] = 0u;
		}
	}

	hash_to_block_.clear();
	warm_head_   = kInvalidKvBlock;
	warm_tail_   = kInvalidKvBlock;
	used_blocks_ = 0u;
	warm_blocks_ = 0u;

	for (uint32_t p = 0u; p < num_blocks_; p++)
		meta_[p] = BlockMeta{};

	free_list_.clear();
	free_list_.reserve(num_blocks_);
	for (uint32_t b = num_blocks_; b-- > 0u;)
		free_list_.push_back(b);
}

void KvBlockPool::free_slot(uint32_t slot_id)
{
	truncate_slot(slot_id, 0u);
}

void KvBlockPool::truncate_slot(uint32_t slot_id, uint32_t keep_blocks)
{
	if (slot_id >= max_slots_)
		return;
	const uint32_t cur = slot_num_blocks_[slot_id];
	if (keep_blocks >= cur)
		return;

	const size_t base = static_cast<size_t>(slot_id) * max_blocks_per_slot_;
	/* Release leaf blocks first so root prefix blocks stay closer to the MRU tail. */
	for (uint32_t b = cur; b-- > keep_blocks;) {
		const uint32_t phys = block_tables_[base + b];
		if (phys != kInvalidKvBlock)
			release_one_block(phys);
		block_tables_[base + b] = kInvalidKvBlock;
		mark_dirty(slot_id, b);
	}
	slot_num_blocks_[slot_id] = keep_blocks;
}

int KvBlockPool::ensure_slot_blocks(uint32_t slot_id, uint32_t end_pos)
{
	if (slot_id >= max_slots_ || end_pos > max_seq_len_)
		return -EINVAL;
	if (end_pos == 0u)
		return 0;

	const uint32_t need_blks = blocks_for_tokens(end_pos);
	const uint32_t cur_blks  = slot_num_blocks_[slot_id];
	if (need_blks <= cur_blks)
		return 0;

	const uint32_t add = need_blks - cur_blks;
	if (add > avail_blocks())
		return -ENOSPC;

	const size_t base = static_cast<size_t>(slot_id) * max_blocks_per_slot_;
	for (uint32_t b = cur_blks; b < need_blks; b++) {
		const uint32_t phys = alloc_one_block();
		block_tables_[base + b] = phys;
		mark_dirty(slot_id, b);
	}
	slot_num_blocks_[slot_id] = need_blks;
	return 0;
}

bool KvBlockPool::can_ensure_batch_blocks(const BatchItem *items, uint32_t n_items) const
{
	if (n_items == 0u)
		return true;
	if (!items || max_slots_ == 0u)
		return false;

	uint32_t need_per_slot[kMaxBatchSlots] = {};
	for (uint32_t i = 0u; i < n_items; i++) {
		const uint32_t sid = items[i].slot_id;
		const uint32_t pos = items[i].pos;
		if (sid >= max_slots_ || pos >= max_seq_len_)
			return false;
		const uint32_t need_blks = blocks_for_tokens(pos + 1u);
		if (need_blks > need_per_slot[sid])
			need_per_slot[sid] = need_blks;
	}

	uint64_t total_add = 0u;
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (need_per_slot[s] > slot_num_blocks_[s])
			total_add += static_cast<uint64_t>(need_per_slot[s] - slot_num_blocks_[s]);
	}

	return total_add <= static_cast<uint64_t>(avail_blocks());
}

int KvBlockPool::ensure_batch_blocks(const BatchItem *items, uint32_t n_items)
{
	if (n_items == 0u)
		return 0;
	if (!items || max_slots_ == 0u)
		return -EINVAL;

	uint32_t need_per_slot[kMaxBatchSlots] = {};
	for (uint32_t i = 0u; i < n_items; i++) {
		const uint32_t sid = items[i].slot_id;
		const uint32_t pos = items[i].pos;
		if (sid >= max_slots_ || pos >= max_seq_len_)
			return -EINVAL;
		const uint32_t need_blks = blocks_for_tokens(pos + 1u);
		if (need_blks > need_per_slot[sid])
			need_per_slot[sid] = need_blks;
	}

	uint64_t total_add = 0u;
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (need_per_slot[s] > slot_num_blocks_[s])
			total_add += static_cast<uint64_t>(need_per_slot[s] - slot_num_blocks_[s]);
	}

	if (total_add > static_cast<uint64_t>(avail_blocks()))
		return -ENOSPC;

	for (uint32_t s = 0u; s < max_slots_; s++) {
		const uint32_t cur_blks = slot_num_blocks_[s];
		if (need_per_slot[s] <= cur_blks)
			continue;
		const size_t base = static_cast<size_t>(s) * max_blocks_per_slot_;
		for (uint32_t b = cur_blks; b < need_per_slot[s]; b++) {
			const uint32_t phys = alloc_one_block();
			block_tables_[base + b] = phys;
			mark_dirty(s, b);
		}
		slot_num_blocks_[s] = need_per_slot[s];
	}
	return 0;
}

int KvBlockPool::prepare_restore_blocks(uint32_t slot_id,
					uint32_t skip_kv_blocks,
					uint32_t copy_seq)
{
	if (slot_id >= max_slots_ || copy_seq > max_seq_len_)
		return -EINVAL;
	const uint32_t cur_blks = slot_num_blocks_[slot_id];
	if (skip_kv_blocks > cur_blks)
		return -EINVAL;
	if (static_cast<uint64_t>(skip_kv_blocks) * kKvBlockSize > copy_seq)
		return -EINVAL;

	const uint32_t need_blks = blocks_for_tokens(copy_seq);
	const uint32_t keep      = skip_kv_blocks;
	const uint32_t new_blks  = (need_blks > keep) ? (need_blks - keep) : 0u;

	/* Count blocks currently held by slot_id in [keep .. cur_blks) with refcount == 1,
	 * which become reclaimable (free or warm) once released by truncate_slot(). */
	uint64_t reclaimable = 0u;
	const size_t base = static_cast<size_t>(slot_id) * max_blocks_per_slot_;
	for (uint32_t b = keep; b < cur_blks; b++) {
		const uint32_t phys = block_tables_[base + b];
		if (phys != kInvalidKvBlock && phys < num_blocks_ &&
		    meta_[phys].refcount == 1u)
			reclaimable++;
	}

	const uint64_t avail = static_cast<uint64_t>(avail_blocks()) + reclaimable;
	if (new_blks > avail)
		return -ENOSPC;

	truncate_slot(slot_id, keep);
	if (need_blks > keep) {
		int rc = ensure_slot_blocks(slot_id, copy_seq);
		if (rc != 0)
			return rc;
	}
	return 0;
}

uint32_t KvBlockPool::count_matching_prefix_blocks(const int32_t *token_ids,
						   uint32_t max_tokens) const
{
	if (!token_ids || max_slots_ == 0u)
		return 0u;

	const uint32_t clamped   = std::min(max_tokens, max_seq_len_);
	const uint32_t full_blks = clamped >> kKvBlockShift;
	if (full_blks == 0u)
		return 0u;

	uint64_t parent_hash = kKvHashSeed;
	uint32_t matched = 0u;
	for (uint32_t b = 0u; b < full_blks; b++) {
		const int32_t *blk_toks = token_ids + static_cast<size_t>(b) * kKvBlockSize;
		const uint64_t h = hash_kv_block(parent_hash, blk_toks);
		auto it = hash_to_block_.find(h);
		if (it == hash_to_block_.end())
			break;

		const uint32_t phys = it->second;
		if (phys >= num_blocks_)
			break;
		const auto &m = meta_[phys];
		if (!m.hashed || m.parent_hash != parent_hash ||
		    std::memcmp(m.tokens.data(), blk_toks, kKvBlockSize * sizeof(int32_t)) != 0)
			break;

		parent_hash = h;
		matched++;
	}
	return matched;
}

uint32_t KvBlockPool::match_and_pin_prefix(uint32_t slot_id,
					   const int32_t *token_ids,
					   uint32_t max_tokens)
{
	if (slot_id >= max_slots_)
		return 0u;
	if (max_tokens > 0u && !token_ids)
		return 0u;
	if (slot_num_blocks_[slot_id] > 0u)
		free_slot(slot_id);
	if (max_tokens == 0u)
		return 0u;

	const uint32_t clamped   = std::min(max_tokens, max_seq_len_);
	const uint32_t full_blks = clamped >> kKvBlockShift;
	if (full_blks == 0u)
		return 0u;

	const size_t base = static_cast<size_t>(slot_id) * max_blocks_per_slot_;
	uint64_t parent_hash = kKvHashSeed;
	uint32_t matched = 0u;

	for (uint32_t b = 0u; b < full_blks; b++) {
		const int32_t *blk_toks = token_ids + static_cast<size_t>(b) * kKvBlockSize;
		const uint64_t h = hash_kv_block(parent_hash, blk_toks);
		auto it = hash_to_block_.find(h);
		if (it == hash_to_block_.end())
			break;

		const uint32_t phys = it->second;
		if (phys >= num_blocks_)
			break;
		auto &m = meta_[phys];
		if (!m.hashed || m.parent_hash != parent_hash ||
		    std::memcmp(m.tokens.data(), blk_toks, kKvBlockSize * sizeof(int32_t)) != 0)
			break;

		if (m.in_warm) {
			warm_remove(phys);
			used_blocks_++;
		}
		m.refcount++;
		block_tables_[base + b] = phys;
		mark_dirty(slot_id, b);
		shared_hits_++;
		parent_hash = h;
		matched++;
	}

	slot_num_blocks_[slot_id] = matched;
	return matched * kKvBlockSize;
}

void KvBlockPool::commit_full_blocks(uint32_t slot_id,
				     const int32_t *all_token_ids,
				     uint32_t pos_start,
				     uint32_t n_tokens)
{
	if (slot_id >= max_slots_ || !all_token_ids || n_tokens == 0u)
		return;
	if (pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
		return;

	const uint32_t end_pos     = pos_start + n_tokens;
	const uint32_t b_first     = pos_start >> kKvBlockShift;
	const uint32_t b_last_excl = end_pos >> kKvBlockShift;
	if (b_last_excl <= b_first)
		return;

	const size_t base = static_cast<size_t>(slot_id) * max_blocks_per_slot_;
	for (uint32_t b = b_first; b < b_last_excl; b++) {
		if (b >= slot_num_blocks_[slot_id])
			break;
		const uint32_t phys = block_tables_[base + b];
		if (phys == kInvalidKvBlock || phys >= num_blocks_)
			break;

		if (meta_[phys].hashed)
			continue;

		uint64_t parent_hash = kKvHashSeed;
		if (b > 0u) {
			const uint32_t prev_phys = block_tables_[base + b - 1u];
			if (prev_phys == kInvalidKvBlock || prev_phys >= num_blocks_ ||
			    !meta_[prev_phys].hashed)
				break;
			parent_hash = meta_[prev_phys].prefix_hash;
		}

		const int32_t *blk_toks = all_token_ids + static_cast<size_t>(b) * kKvBlockSize;
		const uint64_t h = hash_kv_block(parent_hash, blk_toks);

		auto it = hash_to_block_.find(h);
		if (it != hash_to_block_.end()) {
			const uint32_t existing = it->second;
			if (existing < num_blocks_ && meta_[existing].hashed &&
			    meta_[existing].parent_hash == parent_hash &&
			    std::memcmp(meta_[existing].tokens.data(), blk_toks,
					kKvBlockSize * sizeof(int32_t)) == 0) {
				if (existing != phys) {
					if (meta_[existing].in_warm) {
						warm_remove(existing);
						used_blocks_++;
					}
					meta_[existing].refcount++;
					release_one_block(phys);
					block_tables_[base + b] = existing;
					mark_dirty(slot_id, b);
				}
			} else {
				/* Hash collision with a different block: leave phys unhashed. */
				break;
			}
		} else {
			auto &m = meta_[phys];
			m.hashed      = true;
			m.parent_hash = parent_hash;
			m.prefix_hash = h;
			std::memcpy(m.tokens.data(), blk_toks, kKvBlockSize * sizeof(int32_t));
			hash_to_block_[h] = phys;
		}
	}
}

uint32_t KvBlockPool::lookup_block(uint32_t slot_id, uint32_t logical_blk) const
{
	if (slot_id >= max_slots_ || logical_blk >= slot_num_blocks_[slot_id])
		return kInvalidKvBlock;
	return block_tables_[static_cast<size_t>(slot_id) * max_blocks_per_slot_ + logical_blk];
}

bool KvBlockPool::is_block_writable(uint32_t slot_id, uint32_t logical_blk) const
{
	const uint32_t phys = lookup_block(slot_id, logical_blk);
	if (phys == kInvalidKvBlock || phys >= num_blocks_)
		return false;
	const auto &m = meta_[phys];
	return !m.hashed && m.refcount == 1u;
}

uint32_t KvBlockPool::slot_num_blocks(uint32_t slot_id) const
{
	if (slot_id >= max_slots_)
		return 0u;
	return slot_num_blocks_[slot_id];
}

bool KvBlockPool::slot_dirty_range(uint32_t slot_id, uint32_t &lo_out, uint32_t &hi_out) const
{
	if (slot_id >= max_slots_)
		return false;
	const auto &d = slot_dirty_[slot_id];
	if (d.lo >= d.hi)
		return false;
	lo_out = d.lo;
	hi_out = d.hi;
	return true;
}

void KvBlockPool::clear_dirty()
{
	for (auto &d : slot_dirty_) {
		d.lo = 0xFFFFFFFFu;
		d.hi = 0u;
	}
	any_dirty_ = false;
}

KvPoolStats KvBlockPool::stats() const
{
	KvPoolStats s{};
	s.block_size        = kKvBlockSize;
	s.total_blocks      = num_blocks_;
	s.initial_blocks = initial_blocks_;
	s.max_blocks = max_blocks_;
	s.used_blocks       = used_blocks_;
	s.warm_blocks       = warm_blocks_;
	s.free_blocks       = static_cast<uint32_t>(free_list_.size());
	s.shared_block_hits = shared_hits_;
	s.block_evictions   = evictions_;
	s.grow_count = grow_count_;
	s.kv_type_k         = kv_type_k_;
	s.kv_type_v         = kv_type_v_;
	return s;
}

void KvBlockPool::mark_dirty(uint32_t slot_id, uint32_t logical_blk)
{
	auto &d = slot_dirty_[slot_id];
	if (logical_blk < d.lo)
		d.lo = logical_blk;
	if (logical_blk + 1u > d.hi)
		d.hi = logical_blk + 1u;
	any_dirty_ = true;
}

void KvBlockPool::warm_push_mru(uint32_t phys)
{
	auto &m = meta_[phys];
	m.in_warm  = true;
	m.lru_prev = warm_tail_;
	m.lru_next = kInvalidKvBlock;
	if (warm_tail_ != kInvalidKvBlock)
		meta_[warm_tail_].lru_next = phys;
	else
		warm_head_ = phys;
	warm_tail_ = phys;
	warm_blocks_++;
}

void KvBlockPool::warm_remove(uint32_t phys)
{
	auto &m = meta_[phys];
	if (!m.in_warm)
		return;
	if (m.lru_prev != kInvalidKvBlock)
		meta_[m.lru_prev].lru_next = m.lru_next;
	else
		warm_head_ = m.lru_next;

	if (m.lru_next != kInvalidKvBlock)
		meta_[m.lru_next].lru_prev = m.lru_prev;
	else
		warm_tail_ = m.lru_prev;

	m.lru_prev = kInvalidKvBlock;
	m.lru_next = kInvalidKvBlock;
	m.in_warm  = false;
	if (warm_blocks_ > 0u)
		warm_blocks_--;
}

uint32_t KvBlockPool::alloc_one_block()
{
	if (!free_list_.empty()) {
		const uint32_t phys = free_list_.back();
		free_list_.pop_back();
		meta_[phys]          = BlockMeta{};
		meta_[phys].refcount = 1u;
		used_blocks_++;
		return phys;
	}

	if (warm_head_ == kInvalidKvBlock)
		return kInvalidKvBlock;

	const uint32_t phys = warm_head_;
	warm_remove(phys);
	if (meta_[phys].hashed) {
		auto it = hash_to_block_.find(meta_[phys].prefix_hash);
		if (it != hash_to_block_.end() && it->second == phys)
			hash_to_block_.erase(it);
	}
	evictions_++;
	meta_[phys]          = BlockMeta{};
	meta_[phys].refcount = 1u;
	used_blocks_++;
	return phys;
}

void KvBlockPool::release_one_block(uint32_t phys)
{
	if (phys >= num_blocks_)
		return;
	auto &m = meta_[phys];
	if (m.refcount == 0u)
		return;
	m.refcount--;
	if (m.refcount == 0u) {
		if (used_blocks_ > 0u)
			used_blocks_--;
		if (m.hashed)
			warm_push_mru(phys);
		else
			free_list_.push_back(phys);
	}
}

} /* namespace cinder */
