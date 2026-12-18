/*
 * Cinder: engine/weight_materializer.cpp
 *
 * ADR 0002 format-agnostic host weight materialization helpers.
 */
#include "weight_materializer.h"

#include "quant_format.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cinder
{
namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

} /* namespace */

int materialize_f32_rows(const ModelStore &store, const TensorView &tv, size_t rows, size_t cols,
                         std::vector<float> &out, std::string *err)
{
	out.clear();
	uint64_t total = 0u;
	if (rows == 0u || cols == 0u ||
	    __builtin_mul_overflow(static_cast<uint64_t>(rows), static_cast<uint64_t>(cols),
	                           &total) ||
	    total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		set_err(err, "tensor '" + tv.name + "' element count invalid or overflow");
		return -EINVAL;
	}
	if (tv.nelements() != total) {
		set_err(err, "tensor '" + tv.name + "' element count mismatch (got " +
		                     std::to_string(tv.nelements()) + ", expected " +
		                     std::to_string(total) + ")");
		return -EINVAL;
	}

	std::vector<std::vector<uint8_t>> scratch;
	WeightBundle bundle{};
	std::string lerr;
	const int rc = store.materialize_bundle(tv, scratch, bundle, &lerr);
	if (rc != 0) {
		set_err(err, "materialize '" + tv.name + "' failed: " + lerr);
		return (rc < 0) ? rc : -EIO;
	}
	const int vrc = validate_materialized_weight_bundle(bundle, static_cast<uint64_t>(cols),
	                                                    static_cast<uint64_t>(rows));
	if (vrc != 0) {
		set_err(err, "invalid weight bundle layout on '" + tv.name + "'");
		return vrc;
	}

	out.resize(static_cast<size_t>(total));
	for (size_t r = 0u; r < rows; ++r) {
		dequant_weight_row(bundle, static_cast<uint64_t>(r), static_cast<uint64_t>(cols),
		                   out.data() + r * cols);
	}
	for (float v : out) {
		if (!std::isfinite(v)) {
			set_err(err, "tensor '" + tv.name + "' contains non-finite values");
			out.clear();
			return -EINVAL;
		}
	}
	return 0;
}

int materialize_f32_rows(const ModelStore &store, const std::string &name, size_t rows, size_t cols,
                         std::vector<float> &out, std::string *err)
{
	out.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		set_err(err, "missing tensor: " + name);
		return -ENOENT;
	}
	return materialize_f32_rows(store, *tv, rows, cols, out, err);
}

int load_f32_1d(const ModelStore &store, const std::string &name, size_t expected_len,
                std::vector<float> &out, bool optional, std::string *err)
{
	out.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		if (optional)
			return 0;
		set_err(err, "missing tensor: " + name);
		return -ENOENT;
	}
	if (tv->ndims != 1u || tv->dims[0] != static_cast<uint64_t>(expected_len)) {
		set_err(err, "1D tensor '" + name +
		                     "' has unexpected shape (ndims=" + std::to_string(tv->ndims) +
		                     ", dim0=" + std::to_string(tv->dims[0]) +
		                     ", expected=" + std::to_string(expected_len) + ")");
		return -EINVAL;
	}
	return materialize_f32_rows(store, *tv, 1u, expected_len, out, err);
}

int load_f32_2d(const ModelStore &store, const std::string &name, size_t expected_rows,
                size_t expected_cols, std::vector<float> &out, std::string *err)
{
	out.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		set_err(err, "missing tensor: " + name);
		return -ENOENT;
	}
	if (tv->ndims != 2u || tv->dims[1] != static_cast<uint64_t>(expected_rows) ||
	    tv->dims[0] != static_cast<uint64_t>(expected_cols)) {
		set_err(err, "2D tensor '" + name +
		                     "' has unexpected shape (ndims=" + std::to_string(tv->ndims) +
		                     ", dims=[" + std::to_string(tv->dims[1]) + ", " +
		                     std::to_string(tv->dims[0]) + "], expected=[" +
		                     std::to_string(expected_rows) + ", " +
		                     std::to_string(expected_cols) + "])");
		return -EINVAL;
	}
	return materialize_f32_rows(store, *tv, expected_rows, expected_cols, out, err);
}

} /* namespace cinder */
