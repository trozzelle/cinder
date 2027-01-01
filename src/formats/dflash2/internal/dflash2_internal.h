/*
 * Cinder: formats/dflash2/internal/dflash2_internal.h
 *
 * Private constants, error/math helpers, and tensor-op declarations shared
 * across src/formats/dflash2/. Never include outside src/formats/dflash2/.
 */
#ifndef CINDER_FORMATS_DFLASH2_INTERNAL_H
#define CINDER_FORMATS_DFLASH2_INTERNAL_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cinder::dflash2_detail
{

inline constexpr uint32_t kMaxDFlash2Layers = 4096u;
inline constexpr uint64_t kMaxDFlash2Vocab =
	static_cast<uint64_t>(std::numeric_limits<int32_t>::max());

inline bool checked_mul(size_t a, size_t b, size_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline float silu_f32(float x)
{
	return x / (1.0f + std::expf(-x));
}

void rmsnorm_vec(const float *x, const float *w, float *out, uint32_t n, float eps);

void rmsnorm_rows(const float *x, const float *w, float *out, uint32_t n_rows, uint32_t d,
                  float eps);

void linear_rows_raw(const float *x, const float *w, const float *bptr, uint32_t n_rows,
                     uint32_t out_dim, uint32_t in_dim, float *y);

void linear_rows(const float *x, const std::vector<float> &w, const std::vector<float> *bias,
                 uint32_t n_rows, uint32_t out_dim, uint32_t in_dim, float *y);

void apply_rope_neox(float *vec, uint32_t head_dim, uint32_t pos, float theta);

} /* namespace cinder::dflash2_detail */

#endif /* CINDER_FORMATS_DFLASH2_INTERNAL_H */
