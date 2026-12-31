/*
 * Cinder: formats/gguf/reader.cpp
 */

#include "formats/gguf/internal/gguf_internal.h"
#include "quant/ggml_dequant.h"
#include <cerrno>
#include <limits>

namespace cinder
{
using namespace cinder::gguf_detail;

namespace gguf_detail
{

bool is_valid_val_type(uint32_t raw)
{
	return raw <= static_cast<uint32_t>(GgufValType::Float64);
}

size_t min_elem_bytes(GgufValType t)
{
	switch (t) {
	case GgufValType::Uint8:
	case GgufValType::Int8:
	case GgufValType::Bool:
		return 1;
	case GgufValType::Uint16:
	case GgufValType::Int16:
		return 2;
	case GgufValType::Uint32:
	case GgufValType::Int32:
	case GgufValType::Float32:
		return 4;
	case GgufValType::Uint64:
	case GgufValType::Int64:
	case GgufValType::Float64:
	case GgufValType::String:
		return 8;
	case GgufValType::Array:
		return 12;
	}
	return 1;
}

int skip_value(BufReader &r, GgufValType t, int depth, std::string *err)
{
	if (depth > kMaxArrayDepth) {
		set_err(err, "GGUF nested array exceeds maximum depth");
		return -EINVAL;
	}

	switch (t) {
	case GgufValType::Uint8:
	case GgufValType::Int8:
	case GgufValType::Bool:
		return r.skip(1) ? 0 : -EOVERFLOW;
	case GgufValType::Uint16:
	case GgufValType::Int16:
		return r.skip(2) ? 0 : -EOVERFLOW;
	case GgufValType::Uint32:
	case GgufValType::Int32:
	case GgufValType::Float32:
		return r.skip(4) ? 0 : -EOVERFLOW;
	case GgufValType::Uint64:
	case GgufValType::Int64:
	case GgufValType::Float64:
		return r.skip(8) ? 0 : -EOVERFLOW;
	case GgufValType::String: {
		uint64_t len = 0;
		if (!r.read_pod(len) || len > r.remaining())
			return -EOVERFLOW;
		return r.skip(static_cast<size_t>(len)) ? 0 : -EOVERFLOW;
	}
	case GgufValType::Array: {
		uint32_t raw_elem = 0;
		uint64_t count = 0;
		if (!r.read_pod(raw_elem) || !r.read_pod(count))
			return -EOVERFLOW;
		if (!is_valid_val_type(raw_elem)) {
			set_err(err, "GGUF nested array has invalid element type " +
			                     std::to_string(raw_elem));
			return -EINVAL;
		}
		auto elem_t = static_cast<GgufValType>(raw_elem);
		size_t min_sz = min_elem_bytes(elem_t);
		if (count > r.remaining() / min_sz) {
			set_err(err, "GGUF nested array count exceeds remaining file bytes");
			return -EOVERFLOW;
		}
		for (uint64_t i = 0; i < count; i++) {
			int rc = skip_value(r, elem_t, depth + 1, err);
			if (rc != 0)
				return rc;
		}
		return 0;
	}
	}
	return -EINVAL;
}

int read_meta_value(BufReader &r, GgufValType t, GgufMetaEntry &entry, std::string *err)
{
	entry = GgufMetaEntry{};
	entry.type = t;
	switch (t) {
	case GgufValType::Uint8: {
		uint8_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.u64 = v;
		entry.i64 = v;
		return 0;
	}
	case GgufValType::Int8: {
		int8_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.i64 = v;
		if (v >= 0)
			entry.u64 = static_cast<uint64_t>(v);
		return 0;
	}
	case GgufValType::Uint16: {
		uint16_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.u64 = v;
		entry.i64 = v;
		return 0;
	}
	case GgufValType::Int16: {
		int16_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.i64 = v;
		if (v >= 0)
			entry.u64 = static_cast<uint64_t>(v);
		return 0;
	}
	case GgufValType::Uint32: {
		uint32_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.u64 = v;
		entry.i64 = v;
		return 0;
	}
	case GgufValType::Int32: {
		int32_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.i64 = v;
		if (v >= 0)
			entry.u64 = static_cast<uint64_t>(v);
		return 0;
	}
	case GgufValType::Float32: {
		float v = 0.0f;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.f64 = static_cast<double>(v);
		return 0;
	}
	case GgufValType::Bool: {
		uint8_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.b = (v != 0);
		entry.u64 = entry.b ? 1u : 0u;
		entry.i64 = entry.b ? 1 : 0;
		return 0;
	}
	case GgufValType::String:
		return r.read_string(entry.str) ? 0 : -EOVERFLOW;
	case GgufValType::Uint64: {
		uint64_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.u64 = v;
		if (v <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
			entry.i64 = static_cast<int64_t>(v);
		return 0;
	}
	case GgufValType::Int64: {
		int64_t v = 0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.i64 = v;
		if (v >= 0)
			entry.u64 = static_cast<uint64_t>(v);
		return 0;
	}
	case GgufValType::Float64: {
		double v = 0.0;
		if (!r.read_pod(v))
			return -EOVERFLOW;
		entry.f64 = v;
		return 0;
	}
	case GgufValType::Array: {
		uint32_t raw_elem = 0;
		uint64_t count = 0;
		if (!r.read_pod(raw_elem) || !r.read_pod(count))
			return -EOVERFLOW;
		if (!is_valid_val_type(raw_elem)) {
			set_err(err,
			        "GGUF array has invalid element type " + std::to_string(raw_elem));
			return -EINVAL;
		}
		auto elem_t = static_cast<GgufValType>(raw_elem);
		entry.elem_type = elem_t;
		size_t min_sz = min_elem_bytes(elem_t);
		if (count > r.remaining() / min_sz) {
			set_err(err, "GGUF array count exceeds remaining file bytes");
			return -EOVERFLOW;
		}
		size_t n = static_cast<size_t>(count);
		switch (elem_t) {
		case GgufValType::String:
			entry.str_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				if (!r.read_string(entry.str_arr[i]))
					return -EOVERFLOW;
			}
			return 0;
		case GgufValType::Uint8:
		case GgufValType::Bool:
			entry.u64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				uint8_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.u64_arr[i] = v;
			}
			return 0;
		case GgufValType::Uint16:
			entry.u64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				uint16_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.u64_arr[i] = v;
			}
			return 0;
		case GgufValType::Uint32:
			entry.u64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				uint32_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.u64_arr[i] = v;
			}
			return 0;
		case GgufValType::Uint64:
			entry.u64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				uint64_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.u64_arr[i] = v;
			}
			return 0;
		case GgufValType::Int8:
			entry.i64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				int8_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.i64_arr[i] = v;
			}
			return 0;
		case GgufValType::Int16:
			entry.i64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				int16_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.i64_arr[i] = v;
			}
			return 0;
		case GgufValType::Int32:
			entry.i64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				int32_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.i64_arr[i] = v;
			}
			return 0;
		case GgufValType::Int64:
			entry.i64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				int64_t v = 0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.i64_arr[i] = v;
			}
			return 0;
		case GgufValType::Float32:
			entry.f64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				float v = 0.0f;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.f64_arr[i] = static_cast<double>(v);
			}
			return 0;
		case GgufValType::Float64:
			entry.f64_arr.resize(n);
			for (size_t i = 0; i < n; i++) {
				double v = 0.0;
				if (!r.read_pod(v))
					return -EOVERFLOW;
				entry.f64_arr[i] = v;
			}
			return 0;
		case GgufValType::Array:
			for (size_t i = 0; i < n; i++) {
				int rc = skip_value(r, elem_t, 1, err);
				if (rc != 0)
					return rc;
			}
			return 0;
		}
	}
	}
	return -EINVAL;
}

GgmlType decode_ggml_type(uint32_t raw)
{
	switch (raw) {
	case 0:
		return GgmlType::F32;
	case 1:
		return GgmlType::F16;
	case 2:
		return GgmlType::Q4_0;
	case 3:
		return GgmlType::Q4_1;
	case 6:
		return GgmlType::Q5_0;
	case 7:
		return GgmlType::Q5_1;
	case 8:
		return GgmlType::Q8_0;
	case 10:
		return GgmlType::Q2_K;
	case 11:
		return GgmlType::Q3_K;
	case 12:
		return GgmlType::Q4_K;
	case 13:
		return GgmlType::Q5_K;
	case 14:
		return GgmlType::Q6_K;
	case 16:
		return GgmlType::IQ2_XXS;
	case 17:
		return GgmlType::IQ2_XS;
	case 18:
		return GgmlType::IQ3_XXS;
	case 19:
		return GgmlType::IQ1_S;
	case 20:
		return GgmlType::IQ4_NL;
	case 21:
		return GgmlType::IQ3_S;
	case 22:
		return GgmlType::IQ2_S;
	case 23:
		return GgmlType::IQ4_XS;
	case 29:
		return GgmlType::IQ1_M;
	case 30:
		return GgmlType::BF16;
	case 34:
		return GgmlType::TQ1_0;
	case 35:
		return GgmlType::TQ2_0;
	case 39:
		return GgmlType::MXFP4;
	case 40:
		return GgmlType::NVFP4;
	default:
		return GgmlType::Unknown;
	}
}

/* Fallback block/type sizes for extra upstream GGML types so open() can still
 * bounds-check unused auxiliary tensors while parse_model_config() enforces
 * ggml_type_supported() on all consumed model tensors. */
bool raw_ggml_row_nbytes(uint32_t raw, uint64_t ne0, size_t &out_bytes)
{
	if (ne0 == 0)
		return false;
	uint32_t bs = 0;
	size_t ts = 0;

	GgmlType known = decode_ggml_type(raw);
	if (known != GgmlType::Unknown) {
		bs = ggml_block_size(known);
		ts = ggml_type_size(known);
	} else {
		switch (raw) {
		case 9:
			bs = 32;
			ts = 36;
			break; /* Q8_1 */
		case 15:
			bs = 256;
			ts = 292;
			break; /* Q8_K */
		case 24:
			bs = 1;
			ts = 1;
			break; /* I8 */
		case 25:
			bs = 1;
			ts = 2;
			break; /* I16 */
		case 26:
			bs = 1;
			ts = 4;
			break; /* I32 */
		case 27:
			bs = 1;
			ts = 8;
			break; /* I64 */
		case 28:
			bs = 1;
			ts = 8;
			break; /* F64 */
		default:
			return false;
		}
	}

	if (bs == 0 || ts == 0 || (ne0 % bs) != 0)
		return false;

	uint64_t blocks = ne0 / bs;
	uint64_t bytes = 0;
	if (__builtin_mul_overflow(blocks, static_cast<uint64_t>(ts), &bytes))
		return false;
	if (bytes > std::numeric_limits<size_t>::max())
		return false;

	out_bytes = static_cast<size_t>(bytes);
	return true;
}

bool align_up_checked(size_t value, size_t alignment, size_t &out)
{
	if (alignment == 0 || (alignment & (alignment - 1)) != 0)
		return false;
	size_t mask = alignment - 1;
	if (value > std::numeric_limits<size_t>::max() - mask)
		return false;
	out = (value + mask) & ~mask;
	return true;
}

} /* namespace gguf_detail */

} /* namespace cinder */
