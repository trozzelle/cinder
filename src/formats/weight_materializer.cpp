/*
 * Cinder: engine/weight_materializer.cpp
 *
 * ADR 0002 format-agnostic host weight materialization helpers.
 */
#include "formats/weight_materializer.h"

#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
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

int load_expert_vec_f32(const ModelStore &store, const TensorView &tv, uint32_t expert_id,
                        uint32_t n_elems, std::vector<std::vector<uint8_t>> &plane_scratch,
                        std::vector<float> &out, std::string *err)
{
	out.clear();
	if (n_elems == 0u)
		return 0;
	if (tv.ndims == 2u) {
		if (tv.dims[0] != static_cast<uint64_t>(n_elems) ||
		    static_cast<uint64_t>(expert_id) >= tv.dims[1]) {
			set_err(err, "2D expert vec '" + tv.name + "' shape or expert_id mismatch");
			return -EINVAL;
		}
	} else if (tv.ndims == 1u) {
		const bool single_expert_vec =
			(expert_id == 0u && tv.dims[0] == static_cast<uint64_t>(n_elems));
		const bool per_expert_scalar =
			(n_elems == 1u && static_cast<uint64_t>(expert_id) < tv.dims[0]);
		if (!single_expert_vec && !per_expert_scalar) {
			set_err(err,
			        "1D expert vec '" + tv.name + "' length or expert_id mismatch");
			return -EINVAL;
		}
	} else {
		set_err(err, "expert vec '" + tv.name + "' must be 1D or 2D");
		return -EINVAL;
	}

	WeightBundle bundle{};
	std::string lerr;
	const int rc = store.materialize_bundle(tv, plane_scratch, bundle, &lerr);
	if (rc != 0) {
		set_err(err, "materialize expert vec '" + tv.name + "' failed: " + lerr);
		return (rc < 0) ? rc : -EIO;
	}
	if (!weight_format_supports_1d_materialize(bundle.format) || bundle.n_planes != 1u ||
	    bundle.format_flags != 0u || bundle.planes[0].layout != PlaneLayout::RowMajor ||
	    !bundle.planes[0].data) {
		set_err(err, "unsupported bundle format or extra planes for expert vec '" +
		                     tv.name + "'");
		return -ENOTSUP;
	}
	if (bundle.ggml_type != GgmlType::F32 && bundle.ggml_type != GgmlType::F16 &&
	    bundle.ggml_type != GgmlType::BF16) {
		set_err(err, "unsupported dtype for 1D expert vec '" + tv.name + "'");
		return -ENOTSUP;
	}

	const uint64_t row_bytes = ggml_row_nbytes(bundle.ggml_type, n_elems);
	uint64_t byte_off = 0u, byte_end = 0u;
	if (row_bytes == 0u ||
	    __builtin_mul_overflow(static_cast<uint64_t>(expert_id), row_bytes, &byte_off) ||
	    __builtin_add_overflow(byte_off, row_bytes, &byte_end) ||
	    byte_end > static_cast<uint64_t>(bundle.planes[0].nbytes)) {
		set_err(err, "expert vec '" + tv.name + "' index or byte range out of bounds");
		return -EINVAL;
	}

	out.resize(n_elems);
	const uint8_t *row = bundle.planes[0].data + static_cast<size_t>(byte_off);
	if (bundle.ggml_type == GgmlType::F32) {
		std::memcpy(out.data(), row, static_cast<size_t>(row_bytes));
	} else {
		dequantize_row(bundle.ggml_type, row, n_elems, out.data());
	}
	for (float v : out) {
		if (!std::isfinite(v)) {
			set_err(err, "expert vec '" + tv.name + "' contains non-finite values");
			out.clear();
			return -EINVAL;
		}
	}
	return 0;
}

int load_expert_vec_f32(const ModelStore &store, const TensorView &tv, uint32_t expert_id,
                        uint32_t n_elems, std::vector<float> &out, std::string *err)
{
	std::vector<std::vector<uint8_t>> scratch;
	return load_expert_vec_f32(store, tv, expert_id, n_elems, scratch, out, err);
}

const SafetensorsRawTensor *
find_safetensor_alias(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                      const std::string &stem)
{
	static constexpr const char *kPrefixes[] = {"", "model.", "draft_model."};
	for (const char *pfx : kPrefixes) {
		const auto it = raw.find(std::string(pfx) + stem);
		if (it != raw.end())
			return &it->second;
	}
	return nullptr;
}

const SafetensorsRawTensor *
find_safetensor_alias(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                      const std::vector<std::string> &candidates)
{
	for (const std::string &stem : candidates) {
		if (const SafetensorsRawTensor *rt = find_safetensor_alias(raw, stem))
			return rt;
	}
	return nullptr;
}

int decode_raw_safetensor_f32(const SafetensorsRawTensor &rt, std::vector<float> &out,
                              std::string *err)
{
	out.clear();

	size_t elem_bytes = 0u;
	const char *dtype_name = nullptr;
	if (rt.dtype == PlaneDtype::F32) {
		elem_bytes = 4u;
		dtype_name = "F32";
	} else if (rt.dtype == PlaneDtype::F16) {
		elem_bytes = 2u;
		dtype_name = "F16";
	} else if (rt.dtype == PlaneDtype::BF16) {
		elem_bytes = 2u;
		dtype_name = "BF16";
	} else {
		set_err(err, "unsupported tensor dtype on '" + rt.raw_name +
		                     "' (expected F32/F16/BF16)");
		return -ENOTSUP;
	}

	uint64_t nelem64 = 1u;
	for (uint64_t d : rt.shape) {
		if (__builtin_mul_overflow(nelem64, d, &nelem64)) {
			set_err(err, "tensor element count overflow on '" + rt.raw_name + "'");
			return -EINVAL;
		}
	}
	if (nelem64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
		set_err(err, "tensor size overflow on '" + rt.raw_name + "'");
		return -EINVAL;
	}
	const size_t n = static_cast<size_t>(nelem64);
	if (n > out.max_size()) {
		set_err(err,
		        "tensor element count exceeds vector max_size on '" + rt.raw_name + "'");
		return -EINVAL;
	}
	if (rt.nbytes != n * elem_bytes || (n > 0u && !rt.data)) {
		set_err(err, std::string(dtype_name) + " byte mismatch on '" + rt.raw_name + "'");
		return -EINVAL;
	}

	out.resize(n);
	if (rt.dtype == PlaneDtype::F32) {
		if (n > 0u)
			std::memcpy(out.data(), rt.data, n * 4u);
		return 0;
	}
	if (rt.dtype == PlaneDtype::F16) {
		for (size_t i = 0u; i < n; i++)
			out[i] = f16_to_f32(read_u16_le(rt.data + i * 2u));
		return 0;
	}
	for (size_t i = 0u; i < n; i++)
		out[i] = bf16_to_f32(read_u16_le(rt.data + i * 2u));
	return 0;
}

} /* namespace cinder */
