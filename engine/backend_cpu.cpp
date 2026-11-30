/*
 * Cinder Stage 2b.1: engine/backend_cpu.cpp
 *
 * Exact FP32 reference implementation of ComputeBackend serving as the
 * offline numerical oracle for MetalBackend and HipBackend across:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 (hybrid Gated DeltaNet linear + gated full attention)
 *   - GGML quantization formats: F32, F16, BF16, Q8_0, Q4_K, Q6_K
 */

#include "backend.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cinder {
namespace {

/* -------------------------------------------------------------------------- */
/* Exact IEEE-754 FP16 <-> FP32 and BF16 -> FP32 conversions                  */
/* -------------------------------------------------------------------------- */

inline float f16_to_f32(uint16_t h)
{
	uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
	uint32_t exp  = (h >> 10) & 0x1Fu;
	uint32_t mant = h & 0x3FFu;
	uint32_t bits = 0u;

	if (exp == 0u) {
		if (mant == 0u) {
			bits = sign;
		} else {
			int32_t e = 1;
			while ((mant & 0x400u) == 0u) {
				mant <<= 1;
				e--;
			}
			mant &= 0x3FFu;
			bits = sign | (static_cast<uint32_t>(e + 112) << 23) | (mant << 13);
		}
	} else if (exp == 31u) {
		bits = sign | 0x7F800000u | (mant << 13);
	} else {
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}

	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

inline uint16_t f32_to_f16(float f)
{
	uint32_t bits = 0u;
	std::memcpy(&bits, &f, sizeof(bits));

	uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
	uint32_t exp  = (bits >> 23) & 0xFFu;
	uint32_t mant = bits & 0x7FFFFFu;

	if (exp == 0xFFu) {
		if (mant != 0u)
			return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
		return static_cast<uint16_t>(sign | 0x7C00u);
	}

	int32_t e = static_cast<int32_t>(exp) - 112;
	if (e <= 0) {
		if (e < -10)
			return sign;
		uint32_t m = mant | 0x800000u;
		uint32_t shift = static_cast<uint32_t>(14 - e);
		uint32_t round_bit = 1u << (shift - 1u);
		uint32_t sticky = (m & (round_bit - 1u)) != 0u ? 1u : 0u;
		uint32_t half_m = m >> shift;
		if ((m & round_bit) != 0u && (sticky != 0u || (half_m & 1u) != 0u))
			half_m++;
		return static_cast<uint16_t>(sign | half_m);
	}

	if (e >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);

	uint32_t round_bit = 0x1000u;
	uint32_t sticky = (mant & 0x0FFFu) != 0u ? 1u : 0u;
	uint32_t half_m = mant >> 13;
	if ((mant & round_bit) != 0u && (sticky != 0u || (half_m & 1u) != 0u)) {
		half_m++;
		if (half_m == 0x400u) {
			half_m = 0u;
			e++;
			if (e >= 31)
				return static_cast<uint16_t>(sign | 0x7C00u);
		}
	}

	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | half_m);
}

inline float bf16_to_f32(uint16_t b)
{
	uint32_t bits = static_cast<uint32_t>(b) << 16;
	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

inline uint16_t read_u16_le(const uint8_t *p)
{
	return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
				     (static_cast<uint16_t>(p[1]) << 8));
}

inline float silu_f32(float x)
{
	return x / (1.0f + std::expf(-x));
}

inline float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + std::expf(-x));
}

/* -------------------------------------------------------------------------- */
/* Exact upstream ggml block dequantization                                   */
/* -------------------------------------------------------------------------- */

inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t &d, uint8_t &m)
{
	if (j < 4) {
		d = static_cast<uint8_t>(q[j] & 63u);
		m = static_cast<uint8_t>(q[j + 4] & 63u);
	} else {
		d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
		m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
	}
}

void dequantize_row(GgmlType type, const uint8_t *row_ptr, uint64_t ne0, float *out)
{
	switch (type) {
	case GgmlType::F32:
		std::memcpy(out, row_ptr, static_cast<size_t>(ne0) * sizeof(float));
		return;

	case GgmlType::F16:
		for (uint64_t i = 0; i < ne0; i++)
			out[i] = f16_to_f32(read_u16_le(row_ptr + i * 2u));
		return;

	case GgmlType::BF16:
		for (uint64_t i = 0; i < ne0; i++)
			out[i] = bf16_to_f32(read_u16_le(row_ptr + i * 2u));
		return;

	case GgmlType::Q8_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 34u;
			const float d = f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			float *dst = out + b * 32u;
			for (int i = 0; i < 32; i++)
				dst[i] = d * static_cast<float>(qs[i]);
		}
		return;
	}

	case GgmlType::Q4_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 144u;
			const float d    = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;
			float *dst = out + b * 256u;

			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2 * j,     scales, sc0, m0);
				get_scale_min_k4(2 * j + 1, scales, sc1, m1);
				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);
				const uint8_t *q = qs + j * 32;
				float *y = dst + j * 64;
				for (int l = 0; l < 32; l++)
					y[l] = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
				for (int l = 0; l < 32; l++)
					y[32 + l] = d2 * static_cast<float>(q[l] >> 4) - min2;
			}
		}
		return;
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
			float *dst = out + b * 256u;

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
				float *y = dst + j * 64;
				for (int l = 0; l < 32; l++) {
					const uint8_t q1 = static_cast<uint8_t>((q[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
					y[l] = d1 * static_cast<float>(q1) - min1;
				}
				for (int l = 0; l < 32; l++) {
					const uint8_t q2 = static_cast<uint8_t>((q[l] >> 4) + ((qh[l] & u2) ? 16u : 0u));
					y[32 + l] = d2 * static_cast<float>(q2) - min2;
				}
				u1 <<= 2;
				u2 <<= 2;
			}
		}
		return;
	}

	case GgmlType::Q6_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 210u;
			const uint8_t *ql = blk;
			const uint8_t *qh = blk + 128u;
			const auto *sc = reinterpret_cast<const int8_t *>(blk + 192u);
			const float d = f16_to_f32(read_u16_le(blk + 208u));
			float *dst = out + b * 256u;

			for (int n = 0; n < 2; n++) {
				const uint8_t *qlp = ql + n * 64;
				const uint8_t *qhp = qh + n * 32;
				const int8_t  *scp = sc + n * 8;
				float *y = dst + n * 128;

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

					y[l + 0]  = d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1);
					y[l + 32] = d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2);
					y[l + 64] = d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3);
					y[l + 96] = d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4);
				}
			}
		}
		return;
	}

	default:
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
}

float dot_quant_row(GgmlType type, const uint8_t *row_ptr, const float *x, uint64_t ne0)
{
	float sum = 0.0f;

	switch (type) {
	case GgmlType::F32: {
		const auto *w = reinterpret_cast<const float *>(row_ptr);
		for (uint64_t i = 0; i < ne0; i++)
			sum += x[i] * w[i];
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

	default:
		return 0.0f;
	}
}

int load_tensor_f32(const TensorView *tv, std::vector<float> &out)
{
	if (!tv || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	const uint64_t ne0 = tv->dims[0];
	const uint64_t nelements = tv->nelements();
	if (ne0 == 0u || (nelements % ne0) != 0u)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, ne0);
	const uint64_t nrows = nelements / ne0;
	if (row_bytes == 0u || nrows * row_bytes > tv->nbytes)
		return -EINVAL;

	out.resize(static_cast<size_t>(nelements));
	for (uint64_t r = 0; r < nrows; r++)
		dequantize_row(tv->type, tv->data + r * row_bytes, ne0, out.data() + r * ne0);
	return 0;
}

int validate_matrix_tensor(const TensorView *tv, uint64_t expected_in, uint64_t expected_out)
{
	if (!tv || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	if (tv->ndims < 2u || tv->dims[0] != expected_in || tv->dims[1] != expected_out)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, tv->dims[0]);
	if (row_bytes == 0u || tv->dims[1] * row_bytes > tv->nbytes)
		return -EINVAL;
	return 0;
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

		/* Run slice 0 on calling thread */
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

			const uint32_t r0 = (n_rows * tid) / total;
			const uint32_t r1 = (n_rows * (tid + 1u)) / total;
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

struct CpuLayerWeights {
	LayerKind kind = LayerKind::FullAttention;

	std::vector<float> attn_norm_w;
	std::vector<float> ffn_norm_w;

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

	/* LinearAttention (Qwen3.5/3.6 Gated DeltaNet) weights */
	TensorView         attn_qkv;
	TensorView         attn_gate;
	TensorView         ssm_alpha;
	TensorView         ssm_beta;
	TensorView         ssm_out;
	std::vector<float> ssm_dt_bias;
	std::vector<float> ssm_a;
	std::vector<float> ssm_conv1d_w; /* [ssm_qkv_dim, ssm_conv_kernel] */
	std::vector<float> ssm_norm_w;   /* [ssm_val_dim] */

	/* SwiGLU FFN */
	TensorView ffn_gate;
	TensorView ffn_up;
	TensorView ffn_down;
};

struct CpuLayerState {
	/* FullAttention FP16 KV cache: [max_seq_len, n_kv_heads, head_dim] */
	std::vector<uint16_t> k_cache;
	std::vector<uint16_t> v_cache;

	/* LinearAttention FP32 rolling conv1d + DeltaNet S state */
	std::vector<float> conv_state;      /* [ssm_qkv_dim, ssm_conv_kernel - 1] */
	std::vector<float> delta_s;         /* [ssm_val_heads, ssm_key_dim, ssm_val_dim] */
	std::vector<float> snap_conv_state;
	std::vector<float> snap_delta_s;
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

	int load_model(const GgufFile &gguf,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head) override
	{
		if (layer_start > layer_end || layer_end > cfg.n_layers)
			return -EINVAL;
		if (cfg.d_model == 0u || cfg.vocab_size == 0u)
			return -EINVAL;

		cfg_         = cfg;
		layer_start_ = layer_start;
		layer_end_   = layer_end;
		has_embed_   = load_embed;
		has_head_    = load_head;
		layers_.clear();
		states_.clear();
		max_seq_len_ = 0u;

		if (load_embed) {
			const TensorView *emb = gguf.find_tensor("token_embd.weight");
			int rc = validate_matrix_tensor(emb, cfg_.d_model, cfg_.vocab_size);
			if (rc != 0)
				return emb ? rc : -ENOENT;
			token_embd_ = *emb;
		}

		if (load_head) {
			const TensorView *onorm = gguf.find_tensor("output_norm.weight");
			if (!onorm)
				return -ENOENT;
			int rc = load_tensor_f32(onorm, output_norm_w_);
			if (rc != 0 || output_norm_w_.size() != cfg_.d_model)
				return -EINVAL;

			const TensorView *head = gguf.find_tensor("output.weight");
			if (!head && cfg_.tied_embeddings)
				head = gguf.find_tensor("token_embd.weight");
			if (!head)
				return -ENOENT;
			rc = validate_matrix_tensor(head, cfg_.d_model, cfg_.vocab_size);
			if (rc != 0)
				return rc;
			lm_head_ = *head;
		}

		layers_.resize(layer_end_ - layer_start_);
		for (uint32_t l = layer_start_; l < layer_end_; l++) {
			int rc = load_layer(gguf, l, layers_[l - layer_start_]);
			if (rc != 0)
				return rc;
		}

		return 0;
	}

	int alloc_state(uint32_t max_seq_len) override
	{
		if (max_seq_len == 0u)
			return -EINVAL;

		max_seq_len_ = max_seq_len;
		states_.clear();
		states_.resize(layers_.size());

		const size_t kv_elems = static_cast<size_t>(max_seq_len) *
					cfg_.n_kv_heads * cfg_.head_dim;
		const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
					 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
					 : 0u;
		const size_t conv_elems = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist;
		const size_t s_elems = static_cast<size_t>(cfg_.ssm_val_heads) *
				       cfg_.ssm_key_dim * cfg_.ssm_val_dim;

		for (size_t idx = 0; idx < layers_.size(); idx++) {
			if (layers_[idx].kind == LayerKind::FullAttention) {
				states_[idx].k_cache.assign(kv_elems, 0u);
				states_[idx].v_cache.assign(kv_elems, 0u);
			} else {
				states_[idx].conv_state.assign(conv_elems, 0.0f);
				states_[idx].delta_s.assign(s_elems, 0.0f);
				states_[idx].snap_conv_state.assign(conv_elems, 0.0f);
				states_[idx].snap_delta_s.assign(s_elems, 0.0f);
			}
		}

		return 0;
	}

	void reset_state() override
	{
		for (auto &st : states_) {
			std::fill(st.k_cache.begin(), st.k_cache.end(), uint16_t{0});
			std::fill(st.v_cache.begin(), st.v_cache.end(), uint16_t{0});
			std::fill(st.conv_state.begin(), st.conv_state.end(), 0.0f);
			std::fill(st.delta_s.begin(), st.delta_s.end(), 0.0f);
			std::fill(st.snap_conv_state.begin(), st.snap_conv_state.end(), 0.0f);
			std::fill(st.snap_delta_s.begin(), st.snap_delta_s.end(), 0.0f);
		}
	}

	int snapshot_recurrent_state() override
	{
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			if (layers_[idx].kind == LayerKind::LinearAttention) {
				states_[idx].snap_conv_state = states_[idx].conv_state;
				states_[idx].snap_delta_s    = states_[idx].delta_s;
			}
		}
		return 0;
	}

	int rollback_recurrent_state() override
	{
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			if (layers_[idx].kind == LayerKind::LinearAttention) {
				states_[idx].conv_state = states_[idx].snap_conv_state;
				states_[idx].delta_s    = states_[idx].snap_delta_s;
			}
		}
		return 0;
	}

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (!has_embed_ || !token_ids || n_tokens == 0u)
			return -EINVAL;

		const size_t d = cfg_.d_model;
		const size_t row_bytes = ggml_row_nbytes(token_embd_.type, d);
		hidden_.resize(static_cast<size_t>(n_tokens) * d);

		for (uint32_t t = 0; t < n_tokens; t++) {
			int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
			const uint8_t *row_ptr = token_embd_.data +
						 static_cast<size_t>(id) * row_bytes;
			dequantize_row(token_embd_.type, row_ptr, d, hidden_.data() + t * d);
		}
		return 0;
	}

	int run_layer_range(uint32_t layer_start,
			    uint32_t layer_end,
			    uint32_t pos,
			    uint32_t n_tokens) override
	{
		if (layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end || n_tokens == 0u)
			return -EINVAL;
		if (pos + n_tokens > max_seq_len_)
			return -EINVAL;
		if (hidden_.size() < static_cast<size_t>(n_tokens) * cfg_.d_model)
			return -EINVAL;

		const uint32_t d = cfg_.d_model;
		std::vector<float> x_norm(static_cast<size_t>(n_tokens) * d);

		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			const auto &lw = layers_[idx];
			auto &st = states_[idx];

			rmsnorm_rows(hidden_.data(), lw.attn_norm_w.data(), x_norm.data(),
				     n_tokens, d, cfg_.rms_eps);

			if (lw.kind == LayerKind::FullAttention) {
				int rc = run_full_attention(lw, st, x_norm.data(), pos, n_tokens);
				if (rc != 0)
					return rc;
			} else {
				int rc = run_linear_attention(lw, st, x_norm.data(), n_tokens);
				if (rc != 0)
					return rc;
			}

			/* Post-attention / FFN RMSNorm + SwiGLU FFN */
			rmsnorm_rows(hidden_.data(), lw.ffn_norm_w.data(), x_norm.data(),
				     n_tokens, d, cfg_.rms_eps);
			run_swiglu_ffn(lw, x_norm.data(), n_tokens);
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
		if (hidden_.size() < static_cast<size_t>(n_tokens) * d)
			return -EINVAL;

		const uint32_t first_t = last_token_only ? (n_tokens - 1u) : 0u;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;

		std::vector<float> normed(static_cast<size_t>(out_tokens) * d);
		rmsnorm_rows(hidden_.data() + static_cast<size_t>(first_t) * d,
			     output_norm_w_.data(),
			     normed.data(),
			     out_tokens, d, cfg_.rms_eps);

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

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (hidden_.size() < n_elems)
			return -EINVAL;
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;

		auto *dst = static_cast<uint8_t *>(info.cpu_ptr) + byte_offset;
		if (wire_f32) {
			std::memcpy(dst, hidden_.data(), n_bytes);
		} else {
			auto *dst16 = reinterpret_cast<uint16_t *>(dst);
			for (size_t i = 0; i < n_elems; i++)
				dst16[i] = f32_to_f16(hidden_[i]);
		}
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

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;

		hidden_.resize(n_elems);
		const auto *src = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;
		if (wire_f32) {
			std::memcpy(hidden_.data(), src, n_bytes);
		} else {
			const auto *src16 = reinterpret_cast<const uint16_t *>(src);
			for (size_t i = 0; i < n_elems; i++)
				hidden_[i] = f16_to_f32(src16[i]);
		}
		return 0;
	}

	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const override
	{
		if (layer >= cfg_.n_layers)
			return 0u;
		if (cfg_.layer_kind(layer) == LayerKind::FullAttention) {
			return 2u * static_cast<size_t>(n_tokens) *
			       cfg_.n_kv_heads * cfg_.head_dim * sizeof(uint16_t);
		}
		const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
					 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
					 : 0u;
		const size_t conv_elems = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist;
		const size_t s_elems = static_cast<size_t>(cfg_.ssm_val_heads) *
				       cfg_.ssm_key_dim * cfg_.ssm_val_dim;
		return (conv_elems + s_elems) * sizeof(float);
	}

	int export_layer_state(uint32_t layer,
			       uint32_t pos_start,
			       uint32_t n_tokens,
			       cinder_metal_buf_t *shared,
			       size_t byte_offset) override
	{
		if (!shared || layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t idx = layer - layer_start_;
		const auto &lw = layers_[idx];
		const auto &st = states_[idx];
		const size_t need = layer_state_bytes(layer, n_tokens);
		if (byte_offset > info.size || need > info.size - byte_offset)
			return -EINVAL;

		auto *dst = static_cast<uint8_t *>(info.cpu_ptr) + byte_offset;

		if (lw.kind == LayerKind::FullAttention) {
			if (pos_start + n_tokens > max_seq_len_)
				return -EINVAL;
			const size_t stride = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
			const size_t elems  = static_cast<size_t>(n_tokens) * stride;
			const size_t half_bytes = elems * sizeof(uint16_t);
			const size_t off_elems  = static_cast<size_t>(pos_start) * stride;
			if (half_bytes > 0u) {
				std::memcpy(dst, st.k_cache.data() + off_elems, half_bytes);
				std::memcpy(dst + half_bytes, st.v_cache.data() + off_elems, half_bytes);
			}
		} else {
			const size_t conv_bytes = st.conv_state.size() * sizeof(float);
			const size_t s_bytes    = st.delta_s.size() * sizeof(float);
			if (conv_bytes > 0u)
				std::memcpy(dst, st.conv_state.data(), conv_bytes);
			if (s_bytes > 0u)
				std::memcpy(dst + conv_bytes, st.delta_s.data(), s_bytes);
		}
		return 0;
	}

	int import_layer_state(uint32_t layer,
			       uint32_t pos_start,
			       uint32_t n_tokens,
			       cinder_metal_buf_t *shared,
			       size_t byte_offset) override
	{
		if (!shared || layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t idx = layer - layer_start_;
		const auto &lw = layers_[idx];
		auto &st = states_[idx];
		const size_t need = layer_state_bytes(layer, n_tokens);
		if (byte_offset > info.size || need > info.size - byte_offset)
			return -EINVAL;

		const auto *src = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;

		if (lw.kind == LayerKind::FullAttention) {
			if (pos_start + n_tokens > max_seq_len_)
				return -EINVAL;
			const size_t stride = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
			const size_t elems  = static_cast<size_t>(n_tokens) * stride;
			const size_t half_bytes = elems * sizeof(uint16_t);
			const size_t off_elems  = static_cast<size_t>(pos_start) * stride;
			if (half_bytes > 0u) {
				std::memcpy(st.k_cache.data() + off_elems, src, half_bytes);
				std::memcpy(st.v_cache.data() + off_elems, src + half_bytes, half_bytes);
			}
		} else {
			const size_t conv_bytes = st.conv_state.size() * sizeof(float);
			const size_t s_bytes    = st.delta_s.size() * sizeof(float);
			if (conv_bytes > 0u)
				std::memcpy(st.conv_state.data(), src, conv_bytes);
			if (s_bytes > 0u)
				std::memcpy(st.delta_s.data(), src + conv_bytes, s_bytes);
		}
		return 0;
	}

	int sync() override { return 0; }

private:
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

	void apply_rope(float *vec, uint32_t pos) const
	{
		const uint32_t rdim = cfg_.rotary_dim > 0u ? cfg_.rotary_dim : cfg_.head_dim;
		const uint32_t half = rdim / 2u;
		const float theta = cfg_.rope_theta;
		const float fpos  = static_cast<float>(pos);
		const float inv_rdim = 1.0f / static_cast<float>(rdim);

		if (cfg_.rope_neox) {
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

	int load_layer(const GgufFile &gguf, uint32_t l, CpuLayerWeights &lw) const
	{
		const std::string pfx = "blk." + std::to_string(l) + ".";
		lw.kind = cfg_.layer_kind(l);

		const TensorView *anorm = gguf.find_tensor(pfx + "attn_norm.weight");
		if (!anorm)
			return -ENOENT;
		int rc = load_tensor_f32(anorm, lw.attn_norm_w);
		if (rc != 0 || lw.attn_norm_w.size() != cfg_.d_model)
			return -EINVAL;

		const TensorView *fnorm = gguf.find_tensor(pfx + "ffn_norm.weight");
		if (!fnorm)
			fnorm = gguf.find_tensor(pfx + "post_attention_norm.weight");
		if (!fnorm)
			return -ENOENT;
		rc = load_tensor_f32(fnorm, lw.ffn_norm_w);
		if (rc != 0 || lw.ffn_norm_w.size() != cfg_.d_model)
			return -EINVAL;

		if (lw.kind == LayerKind::FullAttention) {
			if (cfg_.n_heads == 0u || cfg_.n_kv_heads == 0u || cfg_.head_dim == 0u)
				return -EINVAL;
			const uint64_t q_dim  = static_cast<uint64_t>(cfg_.n_heads) * cfg_.head_dim;
			const uint64_t kv_dim = static_cast<uint64_t>(cfg_.n_kv_heads) * cfg_.head_dim;

			const TensorView *wq = gguf.find_tensor(pfx + "attn_q.weight");
			const TensorView *wk = gguf.find_tensor(pfx + "attn_k.weight");
			const TensorView *wv = gguf.find_tensor(pfx + "attn_v.weight");
			const TensorView *wo = gguf.find_tensor(pfx + "attn_output.weight");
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

			if (const TensorView *bq = gguf.find_tensor(pfx + "attn_q.bias")) {
				if (load_tensor_f32(bq, lw.attn_q_bias) != 0)
					return -EINVAL;
			}
			if (const TensorView *bk = gguf.find_tensor(pfx + "attn_k.bias")) {
				if (load_tensor_f32(bk, lw.attn_k_bias) != 0)
					return -EINVAL;
			}
			if (const TensorView *bv = gguf.find_tensor(pfx + "attn_v.bias")) {
				if (load_tensor_f32(bv, lw.attn_v_bias) != 0)
					return -EINVAL;
			}
			if (const TensorView *bo = gguf.find_tensor(pfx + "attn_output.bias")) {
				if (load_tensor_f32(bo, lw.attn_output_bias) != 0)
					return -EINVAL;
			}
			if (const TensorView *qn = gguf.find_tensor(pfx + "attn_q_norm.weight")) {
				if (load_tensor_f32(qn, lw.attn_q_norm_w) != 0 ||
				    lw.attn_q_norm_w.size() != cfg_.head_dim)
					return -EINVAL;
			}
			if (const TensorView *kn = gguf.find_tensor(pfx + "attn_k_norm.weight")) {
				if (load_tensor_f32(kn, lw.attn_k_norm_w) != 0 ||
				    lw.attn_k_norm_w.size() != cfg_.head_dim)
					return -EINVAL;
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

			const TensorView *qkv   = gguf.find_tensor(pfx + "attn_qkv.weight");
			const TensorView *gate  = gguf.find_tensor(pfx + "attn_gate.weight");
			const TensorView *alpha = gguf.find_tensor(pfx + "ssm_alpha.weight");
			const TensorView *beta  = gguf.find_tensor(pfx + "ssm_beta.weight");
			const TensorView *dt_b  = gguf.find_tensor(pfx + "ssm_dt.bias");
			const TensorView *ssm_a = gguf.find_tensor(pfx + "ssm_a");
			const TensorView *conv  = gguf.find_tensor(pfx + "ssm_conv1d.weight");
			const TensorView *snorm = gguf.find_tensor(pfx + "ssm_norm.weight");
			const TensorView *sout  = gguf.find_tensor(pfx + "ssm_out.weight");

			if (!qkv || !gate || !alpha || !beta || !dt_b || !ssm_a ||
			    !conv || !snorm || !sout)
				return -ENOENT;

			if (validate_matrix_tensor(qkv, cfg_.d_model, cfg_.ssm_qkv_dim) != 0 ||
			    validate_matrix_tensor(gate, cfg_.d_model, cfg_.ssm_inner_dim) != 0 ||
			    validate_matrix_tensor(alpha, cfg_.d_model, cfg_.ssm_val_heads) != 0 ||
			    validate_matrix_tensor(beta, cfg_.d_model, cfg_.ssm_val_heads) != 0 ||
			    validate_matrix_tensor(sout, cfg_.ssm_inner_dim, cfg_.d_model) != 0)
				return -EINVAL;

			lw.attn_qkv  = *qkv;
			lw.attn_gate = *gate;
			lw.ssm_alpha = *alpha;
			lw.ssm_beta  = *beta;
			lw.ssm_out   = *sout;

			if (load_tensor_f32(dt_b, lw.ssm_dt_bias) != 0 ||
			    lw.ssm_dt_bias.size() != cfg_.ssm_val_heads)
				return -EINVAL;
			if (load_tensor_f32(ssm_a, lw.ssm_a) != 0 ||
			    lw.ssm_a.size() != cfg_.ssm_val_heads)
				return -EINVAL;
			if (load_tensor_f32(snorm, lw.ssm_norm_w) != 0 ||
			    lw.ssm_norm_w.size() != cfg_.ssm_val_dim)
				return -EINVAL;

			std::vector<float> conv_raw;
			if (load_tensor_f32(conv, conv_raw) != 0 ||
			    conv_raw.size() != static_cast<size_t>(cfg_.ssm_conv_kernel) * cfg_.ssm_qkv_dim)
				return -EINVAL;

			if (conv->dims[0] == cfg_.ssm_conv_kernel) {
				lw.ssm_conv1d_w = std::move(conv_raw);
			} else if (conv->dims[0] == cfg_.ssm_qkv_dim &&
				   conv->dims[1] == cfg_.ssm_conv_kernel) {
				lw.ssm_conv1d_w.resize(conv_raw.size());
				for (uint32_t c = 0; c < cfg_.ssm_qkv_dim; c++) {
					for (uint32_t m = 0; m < cfg_.ssm_conv_kernel; m++) {
						lw.ssm_conv1d_w[static_cast<size_t>(c) * cfg_.ssm_conv_kernel + m] =
							conv_raw[static_cast<size_t>(m) * cfg_.ssm_qkv_dim + c];
					}
				}
			} else {
				return -EINVAL;
			}
		}

		const TensorView *fg = gguf.find_tensor(pfx + "ffn_gate.weight");
		const TensorView *fu = gguf.find_tensor(pfx + "ffn_up.weight");
		const TensorView *fd = gguf.find_tensor(pfx + "ffn_down.weight");
		if (!fg || !fu || !fd)
			return -ENOENT;
		if (validate_matrix_tensor(fg, cfg_.d_model, cfg_.d_ff) != 0 ||
		    validate_matrix_tensor(fu, cfg_.d_model, cfg_.d_ff) != 0 ||
		    validate_matrix_tensor(fd, cfg_.d_ff, cfg_.d_model) != 0)
			return -EINVAL;

		lw.ffn_gate = *fg;
		lw.ffn_up   = *fu;
		lw.ffn_down = *fd;
		return 0;
	}

	int run_full_attention(const CpuLayerWeights &lw,
			       CpuLayerState &st,
			       const float *x_norm,
			       uint32_t pos,
			       uint32_t n_tokens)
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

		/* Causal GQA attention reading back from FP16 KV cache */
		std::vector<float> attn_out(static_cast<size_t>(n_tokens) * nh * hd, 0.0f);
		std::vector<float> scores;
		const float scale = 1.0f / std::sqrtf(static_cast<float>(hd));
		const uint32_t gqa_ratio = (nkvh > 0u) ? (nh / nkvh) : 1u;

		for (uint32_t t = 0; t < n_tokens; t++) {
			const uint32_t seq_len = pos + t + 1u;
			scores.resize(seq_len);

			for (uint32_t h = 0; h < nh; h++) {
				const uint32_t kvh = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;
				const float *qh = q_buf.data() + (static_cast<size_t>(t) * nh + h) * hd;

				float max_s = -std::numeric_limits<float>::infinity();
				for (uint32_t s = 0; s < seq_len; s++) {
					const uint16_t *ks = st.k_cache.data() +
							     (static_cast<size_t>(s) * nkvh + kvh) * hd;
					float dot = 0.0f;
					for (uint32_t i = 0; i < hd; i++)
						dot += qh[i] * f16_to_f32(ks[i]);
					const float sc = dot * scale;
					scores[s] = sc;
					if (sc > max_s)
						max_s = sc;
				}

				float sum_e = 0.0f;
				for (uint32_t s = 0; s < seq_len; s++) {
					const float e = std::expf(scores[s] - max_s);
					scores[s] = e;
					sum_e += e;
				}
				const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

				float *oh = attn_out.data() + (static_cast<size_t>(t) * nh + h) * hd;
				std::memset(oh, 0, hd * sizeof(float));
				for (uint32_t s = 0; s < seq_len; s++) {
					const float p = scores[s] * inv_sum;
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

		std::vector<float> proj(static_cast<size_t>(n_tokens) * cfg_.d_model);
		matmul(attn_out.data(), n_tokens, lw.attn_output, &lw.attn_output_bias, proj.data());
		for (size_t i = 0; i < proj.size(); i++)
			hidden_[i] += proj[i];
		return 0;
	}

	int run_linear_attention(const CpuLayerWeights &lw,
				 CpuLayerState &st,
				 const float *x_norm,
				 uint32_t n_tokens)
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
		std::vector<float> pred(v_dim);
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
				/* Matches ggml_gated_delta_net cyclic head mapping (iq1 = iv1 % neq1). */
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
					pred[j] = s;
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
				for (uint32_t j = 0; j < v_dim; j++)
					yo[j] *= silu_f32(zh[j]);
			}
		}

		std::vector<float> proj(static_cast<size_t>(n_tokens) * cfg_.d_model);
		matmul(y_out.data(), n_tokens, lw.ssm_out, nullptr, proj.data());
		for (size_t i = 0; i < proj.size(); i++)
			hidden_[i] += proj[i];
		return 0;
	}

	void run_swiglu_ffn(const CpuLayerWeights &lw, const float *x_norm, uint32_t n_tokens)
	{
		const size_t n_ff = static_cast<size_t>(n_tokens) * cfg_.d_ff;
		std::vector<float> gate(n_ff);
		std::vector<float> up(n_ff);

		matmul(x_norm, n_tokens, lw.ffn_gate, nullptr, gate.data());
		matmul(x_norm, n_tokens, lw.ffn_up,   nullptr, up.data());

		for (size_t i = 0; i < n_ff; i++)
			gate[i] = silu_f32(gate[i]) * up[i];

		std::vector<float> down(static_cast<size_t>(n_tokens) * cfg_.d_model);
		matmul(gate.data(), n_tokens, lw.ffn_down, nullptr, down.data());

		for (size_t i = 0; i < down.size(); i++)
			hidden_[i] += down[i];
	}

	ModelConfig cfg_;
	uint32_t    layer_start_ = 0u;
	uint32_t    layer_end_   = 0u;
	uint32_t    max_seq_len_ = 0u;
	bool        has_embed_   = false;
	bool        has_head_    = false;

	TensorView                  token_embd_;
	TensorView                  lm_head_;
	std::vector<float>          output_norm_w_;
	std::vector<CpuLayerWeights> layers_;
	std::vector<CpuLayerState>   states_;
	std::vector<float>          hidden_;
	std::unique_ptr<SimplePool> pool_;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_cpu_backend()
{
	return std::make_unique<CpuRefBackend>();
}

} /* namespace cinder */
